"""Qwen3 decoder: RMSNorm, RoPE, GQA attention with q/k norm, SwiGLU MLP.

`forward` runs on a flattened 1D ragged batch of `N` tokens with zero padding:

  naive  : input_ids [T] (or [1, T]), no cache. Recomputes the full prefix.
  paged  : input_ids [N], positions [N], PagedKVCache + AttentionMetadata.
           Decode tokens (q_len == 1) and chunked/whole prefill tokens are
           packed into one [N, hidden] tensor so every projection, norm, RoPE,
           and MLP executes once per step.

`logits_indices` selects which token positions in `[0..N-1]` project through
`norm` and `lm_head`. Intermediate prefill chunks that do not emit a token are
never passed through `lm_head`.

Module names match the HF checkpoint (minus the `model.` prefix) so the state
dict loads without a rename table.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cache import AttentionMetadata, PagedKVCache
from .config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Same order as HF: normalize in fp32, cast back, then scale.
        dtype = x.dtype
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * h.to(dtype)


class RotaryEmbedding(nn.Module):
    """cos/sin tables indexed by absolute position. Built once in fp32."""

    cos: torch.Tensor
    sin: torch.Tensor

    def __init__(self, cfg: ModelConfig, device: torch.device):
        super().__init__()
        hd = cfg.head_dim
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2, device=device).float() / hd))
        pos = torch.arange(cfg.max_position_embeddings, device=device).float()
        freqs = pos[:, None] * inv_freq[None, :]          # [P, hd/2]
        emb = torch.cat([freqs, freqs], dim=-1)            # [P, hd]
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    def forward(self, positions: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        # positions [N] -> [N, 1, hd] to broadcast over heads
        return self.cos[positions].to(dtype)[:, None], self.sin[positions].to(dtype)[:, None]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + rotate_half(x) * sin


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.q_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.kv_dim, bias=False)
        self.o_proj = nn.Linear(cfg.q_dim, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps)
        self.scale = cfg.head_dim ** -0.5

    def forward(
        self,
        x: torch.Tensor,                    # [N, hidden]
        cos: torch.Tensor,                  # [N, 1, head_dim]
        sin: torch.Tensor,                  # [N, 1, head_dim]
        cache: PagedKVCache | None,
        meta: AttentionMetadata | None,
    ) -> torch.Tensor:
        cfg = self.cfg
        N = x.shape[0]
        # Project, split heads, per-head RMSNorm (Qwen3 specific), then RoPE.
        q = self.q_norm(self.q_proj(x).view(N, cfg.num_heads, cfg.head_dim))
        k = self.k_norm(self.k_proj(x).view(N, cfg.num_kv_heads, cfg.head_dim))
        v = self.v_proj(x).view(N, cfg.num_kv_heads, cfg.head_dim)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if cache is None:
            # Naive path: single sequence of length N, causal over itself.
            out = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0),
                k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0),
                is_causal=N > 1,
                scale=self.scale,
                enable_gqa=True,
            ).squeeze(0).transpose(0, 1)
        else:
            assert meta is not None, "a cached forward needs AttentionMetadata"
            cache.write(self.layer_idx, meta.slot_mapping, k, v)
            out = cache.attention(self.layer_idx, q, meta, self.scale)

        return self.o_proj(out.reshape(N, cfg.q_dim))


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.self_attn = Attention(cfg, layer_idx)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: PagedKVCache | None,
        meta: AttentionMetadata | None,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache, meta)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen3(nn.Module):
    def __init__(self, cfg: ModelConfig, device: torch.device, dtype: torch.dtype):
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        with torch.device("meta"):
            self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
            self.layers = nn.ModuleList(DecoderLayer(cfg, i) for i in range(cfg.num_layers))
            self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.rotary = RotaryEmbedding(cfg, device)

    @classmethod
    def from_pretrained(
        cls,
        cfg: ModelConfig,
        device: torch.device,
        dtype: torch.dtype,
        model_dir: str | None = None,
    ) -> Qwen3:
        from .weights import load_state_dict, remap_hf_keys, resolve_model_dir

        sd = remap_hf_keys(load_state_dict(resolve_model_dir(cfg, model_dir), device, dtype), cfg)
        model = cls(cfg, device, dtype)
        model.load_state_dict(sd, strict=True, assign=True)
        if cfg.tie_word_embeddings:
            model.lm_head.weight = model.embed_tokens.weight
        return model.eval()

    @classmethod
    def random_init(cls, cfg: ModelConfig, device: torch.device, dtype: torch.dtype, seed: int = 0) -> Qwen3:
        """Random weights, no checkpoint. Matrices ~ N(0, 1/fan_in), norms at 1.

        For tests and benchmarks that only need the shapes: every exact gate
        (cache == naive, batched == single) holds whatever the weights are.
        """
        model = cls(cfg, device, dtype)
        model.to_empty(device=device)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name.endswith("norm.weight"):
                    p.fill_(1.0)
                else:
                    p.copy_(torch.randn(p.shape, generator=g) * p.shape[-1] ** -0.5)
        model.to(dtype)
        model.rotary = RotaryEmbedding(cfg, device)   # to_empty wiped its tables
        if cfg.tie_word_embeddings:
            model.lm_head.weight = model.embed_tokens.weight
        return model.eval()

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,                    # [N] (or [1, T] for naive single-sequence calls)
        positions: torch.Tensor,                    # [N] (or [1, T])
        cache: PagedKVCache | None = None,
        meta: AttentionMetadata | None = None,
        logits_indices: torch.Tensor | None = None,  # [M] indices into [N]; None => last token [-1:]
    ) -> torch.Tensor:
        """Logits [M, vocab] for selected positions (or [1, vocab] for the final token)."""
        if input_ids.ndim == 2:
            assert input_ids.shape[0] == 1 and cache is None, "2D input is only supported for naive [1, T]"
            input_ids = input_ids[0]
            positions = positions[0]
        x = self.embed_tokens(input_ids)
        cos, sin = self.rotary(positions, x.dtype)
        for layer in self.layers:
            x = layer(x, cos, sin, cache, meta)
        if logits_indices is None:
            x = x[-1:]
        elif logits_indices.numel() == 0:
            return torch.empty((0, self.cfg.vocab_size), device=x.device, dtype=x.dtype)
        else:
            x = x[logits_indices]
        return self.lm_head(self.norm(x))

    def param_bytes(self) -> int:
        seen = set()
        total = 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel() * p.element_size()
        return total


# --- single-sequence generation, the oracle for everything batched ---------


@torch.no_grad()
def generate_naive(model: Qwen3, prompt_ids: list[int], max_new_tokens: int,
                   eos_ids: tuple[int, ...] = (), on_token=None) -> list[int]:
    """No cache. Every step re-runs the forward pass over the entire sequence."""
    ids = list(prompt_ids)
    out: list[int] = []
    for _ in range(max_new_tokens):
        x = torch.tensor(ids, dtype=torch.long, device=model.device)
        pos = torch.arange(len(ids), dtype=torch.long, device=model.device)
        tok = int(model(x, pos).argmax(-1).item())
        ids.append(tok)
        out.append(tok)
        if on_token:
            on_token(tok)
        if tok in eos_ids:
            break
    return out


@torch.no_grad()
def generate_cached(model: Qwen3, cache: PagedKVCache, prompt_ids: list[int], max_new_tokens: int,
                    eos_ids: tuple[int, ...] = (), on_token=None) -> list[int]:
    """Prefill once into paged blocks, then decode one position per step. Batch size 1."""
    blocks = cache.alloc_blocks(cache.blocks_for(len(prompt_ids)))
    try:
        x = torch.tensor(prompt_ids, dtype=torch.long, device=model.device)
        pos = torch.arange(len(prompt_ids), dtype=torch.long, device=model.device)
        if len(prompt_ids) == 1:
            meta = cache.build_metadata([(blocks, 0)], [])
        else:
            meta = cache.build_metadata([], [(blocks, 0, len(prompt_ids))])
        tok = int(model(x, pos, cache, meta).argmax(-1).item())
        out = [tok]
        if on_token:
            on_token(tok)
        n = len(prompt_ids)
        while len(out) < max_new_tokens and tok not in eos_ids:
            needed = cache.blocks_for(n + 1) - len(blocks)
            if needed > 0:
                blocks.extend(cache.alloc_blocks(needed))
            x = torch.tensor([tok], dtype=torch.long, device=model.device)
            pos = torch.tensor([n], dtype=torch.long, device=model.device)
            meta = cache.build_metadata([(blocks, n)], [])
            tok = int(model(x, pos, cache, meta).argmax(-1).item())
            out.append(tok)
            n += 1
            if on_token:
                on_token(tok)
        return out
    finally:
        cache.free_blocks(blocks)
