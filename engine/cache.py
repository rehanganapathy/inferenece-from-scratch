"""Paged KV cache with fixed-size blocks and unified ragged attention metadata.

A pool of `num_blocks` physical blocks, each holding `block_size` token
positions across every layer:

    k, v : [num_layers, num_blocks, block_size, num_kv_heads, head_dim]

Sequences allocate blocks on demand as they grow and return them immediately on
retirement or preemption. No contiguous `max_len` reservation, no slot packing,
and no KV copies when requests join or leave the batch.

The hot path operates on a unified 1D ragged batch of `N` tokens (decode tokens
and prefill chunks packed together with zero padding):
  * `write` scatters `[N, num_kv_heads, head_dim]` K/V into the flat block pool
    in a single indexed put per tensor using `meta.slot_mapping`.
  * `attention` runs batched paged decode attention over the `num_decode`
    single-token queries at the front of `[N]` and ragged paged prefill
    attention over each multi-token chunk after them. All masks are built once
    per step in `build_metadata`, never per layer.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .config import ModelConfig


@dataclass(frozen=True)
class PrefillSeq:
    """One multi-token chunk (`q_len > 1`) inside a unified ragged batch."""

    q_start: int
    q_len: int
    kv_len: int
    block_ids: torch.Tensor       # [num_seq_blocks] long
    mask: torch.Tensor | None     # None for start_pos == 0 (pure causal), else [1, 1, q_len, kv_len] bool
    is_causal: bool


@dataclass(frozen=True)
class AttentionMetadata:
    """Per-step paging metadata shared across every transformer layer."""

    slot_mapping: torch.Tensor             # [N] long: physical_block * block_size + offset
    num_decode: int                        # leading q_len == 1 queries in [N]
    decode_block_table: torch.Tensor | None  # [num_decode, max_blocks] long
    decode_max_kv_len: int
    decode_mask: torch.Tensor | None       # [num_decode, 1, 1, max_kv_len] bool, or None when uniform
    prefills: tuple[PrefillSeq, ...]       # trailing q_len > 1 chunks in [N]


class PagedKVCache:
    def __init__(
        self,
        cfg: ModelConfig,
        num_blocks: int,
        block_size: int = 16,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float32,
        max_seq_len: int | None = None,
    ):
        if num_blocks < 1:
            raise ValueError("num_blocks must be >= 1")
        if block_size < 1:
            raise ValueError("block_size must be >= 1")
        self.cfg = cfg
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.device = device
        self.dtype = dtype
        self.max_seq_len = min(max_seq_len, self.capacity_tokens) if max_seq_len is not None else self.capacity_tokens

        shape = (cfg.num_layers, num_blocks, block_size, cfg.num_kv_heads, cfg.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        # Flat views for single-op ragged scatter writes: [num_layers, num_blocks * block_size, kv_heads, head_dim].
        self._k_flat = self.k.view(cfg.num_layers, num_blocks * block_size, cfg.num_kv_heads, cfg.head_dim)
        self._v_flat = self.v.view(cfg.num_layers, num_blocks * block_size, cfg.num_kv_heads, cfg.head_dim)
        # LIFO free stack initialized in reverse so lowest block IDs allocate first.
        self._free: list[int] = list(range(num_blocks - 1, -1, -1))
        self._arange = torch.arange(min(self.max_seq_len, cfg.max_position_embeddings), device=device)

    @classmethod
    def for_slots(
        cls,
        cfg: ModelConfig,
        num_slots: int,
        max_len: int,
        device: torch.device,
        dtype: torch.dtype,
        block_size: int = 16,
    ) -> PagedKVCache:
        """Size a paged pool to match the token budget of `num_slots * max_len`."""
        blocks_per_slot = (max_len + block_size - 1) // block_size
        return cls(cfg, num_slots * blocks_per_slot, block_size, device, dtype, max_seq_len=max_len)

    # --- block bookkeeping --------------------------------------------------

    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_used(self) -> int:
        return self.num_blocks - len(self._free)

    @property
    def capacity_tokens(self) -> int:
        return self.num_blocks * self.block_size

    def blocks_for(self, n_tokens: int) -> int:
        if n_tokens <= 0:
            return 0
        return (n_tokens + self.block_size - 1) // self.block_size

    def alloc_blocks(self, n: int) -> list[int]:
        """Allocate `n` physical block IDs in O(n)."""
        if n == 0:
            return []
        if n > len(self._free):
            raise RuntimeError(f"KV block pool exhausted: requested {n}, free {len(self._free)}")
        out = self._free[-n:]
        del self._free[-n:]
        out.reverse()
        return out

    def free_blocks(self, blocks: list[int]) -> None:
        """Return physical block IDs to the free pool in O(len(blocks))."""
        self._free.extend(blocks)

    def nbytes(self) -> int:
        return self.k.numel() * self.k.element_size() * 2

    def _positions_arange(self, length: int) -> torch.Tensor:
        if length > self._arange.shape[0]:
            self._arange = torch.arange(length, device=self.device)
        return self._arange[:length]

    # --- step metadata ------------------------------------------------------

    def build_metadata(
        self,
        decode_seqs: list[tuple[list[int], int]],        # (block_table, pos) for q_len == 1
        prefill_seqs: list[tuple[list[int], int, int]],  # (block_table, start_pos, q_len) for q_len > 1
    ) -> AttentionMetadata:
        """Build paging tensors and attention masks once per step."""
        bs = self.block_size
        dev = self.device
        slot_ids: list[int] = []

        for block_table, pos in decode_seqs:
            slot_ids.append(block_table[pos // bs] * bs + (pos % bs))

        for block_table, start_pos, q_len in prefill_seqs:
            for pos in range(start_pos, start_pos + q_len):
                slot_ids.append(block_table[pos // bs] * bs + (pos % bs))

        slot_mapping = torch.tensor(slot_ids, dtype=torch.long, device=dev)

        num_decode = len(decode_seqs)
        decode_block_table: torch.Tensor | None = None
        decode_max_kv_len = 0
        decode_mask: torch.Tensor | None = None

        if num_decode > 0:
            kv_lens = [pos + 1 for _, pos in decode_seqs]
            decode_max_kv_len = max(kv_lens)
            max_blocks = self.blocks_for(decode_max_kv_len)
            padded_tables = [
                bt[:max_blocks] + [0] * (max_blocks - min(len(bt), max_blocks))
                for bt, _ in decode_seqs
            ]
            decode_block_table = torch.tensor(padded_tables, dtype=torch.long, device=dev)
            if num_decode > 1 and any(kv != decode_max_kv_len for kv in kv_lens):
                kv_lens_t = torch.tensor(kv_lens, dtype=torch.long, device=dev)
                pos_ar = self._positions_arange(decode_max_kv_len)[None, None, None, :]
                decode_mask = pos_ar < kv_lens_t[:, None, None, None]

        prefills: list[PrefillSeq] = []
        offset = num_decode
        for block_table, start_pos, q_len in prefill_seqs:
            kv_len = start_pos + q_len
            n_blocks = self.blocks_for(kv_len)
            block_ids = torch.tensor(block_table[:n_blocks], dtype=torch.long, device=dev)
            if start_pos == 0:
                mask, is_causal = None, True
            else:
                k_pos = self._positions_arange(kv_len)[None, :]
                q_pos = self._positions_arange(kv_len)[start_pos:kv_len, None]
                mask = (k_pos <= q_pos)[None, None]
                is_causal = False
            prefills.append(
                PrefillSeq(
                    q_start=offset,
                    q_len=q_len,
                    kv_len=kv_len,
                    block_ids=block_ids,
                    mask=mask,
                    is_causal=is_causal,
                )
            )
            offset += q_len

        return AttentionMetadata(
            slot_mapping=slot_mapping,
            num_decode=num_decode,
            decode_block_table=decode_block_table,
            decode_max_kv_len=decode_max_kv_len,
            decode_mask=decode_mask,
            prefills=tuple(prefills),
        )

    # --- hot path -----------------------------------------------------------

    def write(
        self,
        layer: int,
        slot_mapping: torch.Tensor,  # [N] long
        k: torch.Tensor,             # [N, num_kv_heads, head_dim]
        v: torch.Tensor,             # [N, num_kv_heads, head_dim]
    ) -> None:
        """Scatter K/V for all `N` ragged tokens into physical blocks."""
        self._k_flat[layer, slot_mapping] = k
        self._v_flat[layer, slot_mapping] = v

    def attention(
        self,
        layer: int,
        q: torch.Tensor,             # [N, num_heads, head_dim]
        meta: AttentionMetadata,
        scale: float,
    ) -> torch.Tensor:               # [N, num_heads, head_dim]
        """Paged attention over the unified ragged batch (decode + prefill)."""
        kv_heads = self.cfg.num_kv_heads
        head_dim = self.cfg.head_dim
        k_layer = self.k[layer]
        v_layer = self.v[layer]
        parts: list[torch.Tensor] = []

        if meta.num_decode > 0:
            assert meta.decode_block_table is not None
            B_d = meta.num_decode
            q_dec = q[:B_d].unsqueeze(2)  # [B_d, num_heads, 1, head_dim]
            k_dec = (
                k_layer[meta.decode_block_table]
                .reshape(B_d, -1, kv_heads, head_dim)[:, : meta.decode_max_kv_len]
                .transpose(1, 2)
            )
            v_dec = (
                v_layer[meta.decode_block_table]
                .reshape(B_d, -1, kv_heads, head_dim)[:, : meta.decode_max_kv_len]
                .transpose(1, 2)
            )
            out_dec = F.scaled_dot_product_attention(
                q_dec, k_dec, v_dec,
                attn_mask=meta.decode_mask, is_causal=False, scale=scale, enable_gqa=True,
            ).squeeze(2)  # [B_d, num_heads, head_dim]
            parts.append(out_dec)

        for p in meta.prefills:
            q_p = q[p.q_start : p.q_start + p.q_len].transpose(0, 1).unsqueeze(0)  # [1, H, q_len, D]
            k_p = k_layer[p.block_ids].reshape(-1, kv_heads, head_dim)[: p.kv_len].transpose(0, 1).unsqueeze(0)
            v_p = v_layer[p.block_ids].reshape(-1, kv_heads, head_dim)[: p.kv_len].transpose(0, 1).unsqueeze(0)
            out_p = F.scaled_dot_product_attention(
                q_p, k_p, v_p,
                attn_mask=p.mask, is_causal=p.is_causal, scale=scale, enable_gqa=True,
            ).squeeze(0).transpose(0, 1)  # [q_len, H, D]
            parts.append(out_p)

        if len(parts) == 1:
            return parts[0]
        return torch.cat(parts, dim=0)
