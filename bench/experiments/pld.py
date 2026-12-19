"""Prompt-lookup speculative decoding on the phase 1 engine. Greedy, lossless by construction.
Draft = tokens that followed the most recent earlier occurrence of the trailing n-gram.
Verify = one forward over [last_tok, d1..dk] through the existing KV cache (mask path)."""
import os, sys, time, json
import torch
from engine.cache import KVPool
from engine.config import QWEN3_0_6B as CFG, pick_device, pick_dtype
from engine.model import Qwen3, generate_cached
from engine.tokenizer import load_tokenizer
from engine.weights import resolve_model_dir

dev = pick_device(os.environ.get("DEVICE")); dtype = pick_dtype(dev, os.environ.get("DTYPE", "fp32"))
mdir = resolve_model_dir(CFG); tok = load_tokenizer(mdir)
model = Qwen3.from_pretrained(CFG, dev, dtype, str(mdir))
cache = KVPool(CFG, 1, 2048, dev, dtype)
EOS = CFG.eos_token_ids

@torch.no_grad()
def forward_all(ids, pos, slots):
    kv_len = int(pos.max()) + 1
    x = model.embed_tokens(ids); cos, sin = model.rotary(pos, x.dtype)
    for layer in model.layers:
        x = layer(x, cos, sin, pos, cache, slots, kv_len)
    return model.lm_head(model.norm(x))[0].argmax(-1).tolist()

def lookup(ids, k, nmax=3, nmin=2):
    for n in range(nmax, nmin - 1, -1):
        if len(ids) <= n: continue
        tail = ids[-n:]
        for s in range(len(ids) - n - 1, -1, -1):
            if ids[s:s + n] == tail:
                d = ids[s + n:s + n + k]
                if d: return d
    return []

@torch.no_grad()
def generate_pld(prompt_ids, max_new, k=10):
    slot = cache.alloc(); slots = slice(slot, slot + 1); st = dict(fwd=0, drafted=0, accepted=0)
    try:
        x = torch.tensor([prompt_ids], device=dev); pos = torch.arange(len(prompt_ids), device=dev)[None]
        t = forward_all(x, pos, slots)[-1]; st["fwd"] += 1
        out = [t]; n = len(prompt_ids)          # t sits at position n, not yet in cache
        while len(out) < max_new and out[-1] not in EOS:
            draft = lookup(prompt_ids + out, min(k, max_new - len(out) - 1, cache.max_len - n - 1))
            seq = [out[-1]] + draft
            x = torch.tensor([seq], device=dev); pos = torch.arange(n, n + len(seq), device=dev)[None]
            pred = forward_all(x, pos, slots); st["fwd"] += 1; st["drafted"] += len(draft)
            m = 0
            while m < len(draft) and pred[m] == draft[m] and draft[m] not in EOS: m += 1
            st["accepted"] += m
            new = pred[:m + 1]                  # m accepted drafts (== pred[:m]) + 1 free token
            for i, tk in enumerate(new):
                if tk in EOS: new = new[:i + 1]; break
            new = new[:max_new - len(out)]
            out += new; n += len(new)
        return out, st
    finally:
        cache.release(slot)

CODE = '''def moving_average(values, window):
    if window <= 0:
        raise ValueError("window must be positive")
    result = []
    total = 0.0
    for i, value in enumerate(values):
        total += value
        if i >= window:
            total -= values[i - window]
        if i >= window - 1:
            result.append(total / window)
    return result
'''
DOC = ("The Aldgate lighthouse was built in 1842 on a basalt outcrop two miles off the coast. Its lamp originally "
       "burned whale oil and was visible for eleven nautical miles. In 1907 the keeper, Thomas Wren, recorded a storm "
       "that broke every pane in the lantern room. The lamp was converted to electricity in 1931 and automated in 1978. "
       "Today the tower is maintained by a volunteer trust that opens it to visitors on the first Sunday of each month.")
PROMPTS = {
 "code edit (copy-heavy)": f"Rename the variable `result` to `averages` in this function and return the full function, nothing else.\n\n```python\n{CODE}```",
 "extract from document": f"Copy out, word for word, every sentence from this text that contains a year.\n\n{DOC}",
 "summarize document": f"Summarize this in two sentences.\n\n{DOC}",
 "free-form": "Explain why a KV cache makes autoregressive decoding faster.",
}
def sync():
    if dev.type == "mps": torch.mps.synchronize()
    elif dev.type == "cuda": torch.cuda.synchronize()

N = 200; rows = []
generate_cached(model, cache, tok.encode("warm up"), 8, EOS); generate_pld(tok.encode("warm up warm up warm"), 8)
for name, p in PROMPTS.items():
    ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False))
    sync(); t0 = time.perf_counter(); base = generate_cached(model, cache, ids, N, EOS); sync(); tb = time.perf_counter() - t0
    for k in (5, 10, 20):
        sync(); t0 = time.perf_counter(); out, st = generate_pld(ids, N, k); sync(); ts = time.perf_counter() - t0
        rows.append(dict(prompt=name, prompt_len=len(ids), k=k, tokens=len(out), exact=out == base,
                         base_tps=round(len(base) / tb, 1), pld_tps=round(len(out) / ts, 1), speedup=round((len(out)/ts) / (len(base)/tb), 2),
                         forwards=st["fwd"], tok_per_fwd=round(len(out) / st["fwd"], 2),
                         accept=round(st["accepted"] / max(st["drafted"], 1), 2)))
        print(json.dumps(rows[-1]), flush=True)
print("device", dev, dtype)
