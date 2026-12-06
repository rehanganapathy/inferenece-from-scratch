"""A model and tokenizer that need no download, for the fast test tier.

The exact gates (cache == naive, batched == single-request oracle) hold for any
weights, so a 2-layer random-init Qwen3 exercises the same code paths as the
real checkpoint in milliseconds on CPU.
"""

from __future__ import annotations

import torch

from engine.config import ModelConfig
from engine.model import Qwen3

IM_START, IM_END, EOT = 256, 257, 258

TINY = ModelConfig(
    name="tiny",
    hf_repo="",
    vocab_size=300,
    hidden_size=64,
    intermediate_size=128,
    num_layers=2,
    num_heads=4,
    num_kv_heads=2,
    head_dim=16,
    rms_norm_eps=1e-6,
    rope_theta=10_000.0,
    max_position_embeddings=8192,
    tie_word_embeddings=True,
    eos_token_ids=(IM_END, EOT),
    pad_token_id=EOT,
)


def tiny_model(device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32,
               seed: int = 0, never_eos: bool = True) -> Qwen3:
    """Random weights. With `never_eos` the EOS embedding rows are zeroed, so their
    logit is always 0 while the argmax is well above it: greedy runs to max_tokens,
    which makes generation lengths deterministic."""
    m = Qwen3.random_init(TINY, torch.device(device), dtype, seed=seed)
    if never_eos:
        with torch.no_grad():
            for t in TINY.eos_token_ids:
                m.embed_tokens.weight[t] = 0
    return m


class ByteTokenizer:
    """UTF-8 bytes as token ids 0..255, plus three specials. Multi-byte characters
    span several tokens, which exercises the incremental detokenizer's hold-back."""

    SPECIAL = {IM_START: "<|im_start|>", IM_END: "<|im_end|>", EOT: "<|endoftext|>"}
    ROLES = ("system", "user", "assistant", "tool")

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        out = bytearray()
        for i in ids:
            if i < 256:
                out.append(i)
            elif not skip_special_tokens and i in self.SPECIAL:
                out += self.SPECIAL[i].encode()
        return out.decode("utf-8", errors="replace")

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True,
                            enable_thinking=False) -> str:
        parts = []
        for m in messages:
            if m["role"] not in self.ROLES:
                raise ValueError(f"unknown role {m['role']!r}")
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)
