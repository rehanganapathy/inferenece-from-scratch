"""Where does decode time go on Apple silicon? Cumulative ablations of per-step overhead."""
import os, sys, time, json
import torch, torch.nn.functional as F
from engine.cache import KVPool
from engine.config import QWEN3_0_6B as CFG, pick_dtype
from engine.model import Qwen3, apply_rope
from engine.tokenizer import load_tokenizer
from engine.weights import resolve_model_dir

mdir = resolve_model_dir(CFG); tok = load_tokenizer(mdir)
TEXT = open(os.path.join(os.path.dirname(__file__), "pld.py")).read()
STEPS = int(os.environ.get("STEPS", "120"))

def sync(dev):
    if dev.type == "mps": torch.mps.synchronize()

def native_norm(n, x):
    return n.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + n.eps))

@torch.no_grad()
def fast_forward(model, cache, ids, pos, slots, kv_len, pos_list, o):
    cfg = model.cfg; B, T = ids.shape
    norm = (lambda n, x: native_norm(n, x)) if o.get("native_norm") else (lambda n, x: n(x))
    x = model.embed_tokens(ids); cos, sin = model.rotary(pos, x.dtype)
    if B == 1 and o.get("no_mask_b1"): mask = None
    else: mask = cache._arange[:kv_len][None, None, None, :] <= pos[:, None, :, None]
    for li, layer in enumerate(model.layers):
        a = layer.self_attn; h = norm(layer.input_layernorm, x)
        q = norm(a.q_norm, a.q_proj(h).view(B, T, cfg.num_heads, cfg.head_dim)).transpose(1, 2)
        k = norm(a.k_norm, a.k_proj(h).view(B, T, cfg.num_kv_heads, cfg.head_dim)).transpose(1, 2)
        v = a.v_proj(h).view(B, T, cfg.num_kv_heads, cfg.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin); k = apply_rope(k, cos, sin)
        if B == 1 and o.get("slice_write"):
            p = pos_list[0]; cache.k[li, slots.start, :, p] = k[0, :, 0]; cache.v[li, slots.start, :, p] = v[0, :, 0]
        else:
            cache.write(li, slots, pos, k, v)
        out = F.scaled_dot_product_attention(q, cache.k[li, slots, :, :kv_len], cache.v[li, slots, :, :kv_len],
                                             attn_mask=mask, scale=a.scale, enable_gqa=True)
        x = x + a.o_proj(out.transpose(1, 2).reshape(B, T, cfg.q_dim))
        x = x + layer.mlp(norm(layer.post_attention_layernorm, x))
    return model.lm_head(norm(model.norm, x[:, -1:]))[:, 0]

def run(model, cache, B, o):
    dev = model.device
    base = tok.encode(TEXT)
    lens = [150 + 23 * i for i in range(B)]
    toks = []
    for i, L in enumerate(lens):
        ids = torch.tensor([base[i * 7:i * 7 + L]], device=dev); pos = torch.arange(L, device=dev)[None]
        toks.append(int(model(ids, pos, cache, slice(i, i + 1)).argmax(-1).item()))
    slots = slice(0, B); hist = [list(toks)]
    cur = torch.tensor([[t] for t in toks], device=dev)
    sync(dev); t0 = time.perf_counter()
    for s in range(STEPS):
        pl = [L + s for L in lens]
        pos = torch.tensor([[p] for p in pl], device=dev)
        if o is None: logits = model(cur, pos, cache, slots)
        else: logits = fast_forward(model, cache, cur, pos, slots, max(pl) + 1, pl, o)
        nxt = logits.argmax(-1, keepdim=True)
        row = nxt[:, 0].tolist(); hist.append(row)
        cur = nxt if (o and o.get("stay_on_device")) else torch.tensor([[t] for t in row], device=dev)
    sync(dev); dt = time.perf_counter() - t0
    return B * STEPS / dt, 1000 * dt / STEPS, hist

VARIANTS = [("baseline (model.forward)", None), ("+ kv_len from Python, mask built once per step", {}),
            ("+ next ids stay on device", {"stay_on_device": 1}),
            ("+ slice write, no mask at B=1", {"stay_on_device": 1, "slice_write": 1, "no_mask_b1": 1}),
            ("+ RMSNorm without fp32 round trip", {"stay_on_device": 1, "slice_write": 1, "no_mask_b1": 1, "native_norm": 1})]
for devname, dt in [("mps", "fp32"), ("mps", "fp16"), ("cpu", "fp32")]:
    dev = torch.device(devname); dtype = pick_dtype(dev, dt)
    model = Qwen3.from_pretrained(CFG, dev, dtype, str(mdir)); cache = KVPool(CFG, 8, 1024, dev, dtype)
    for B in (1, 8):
        ref = None
        for name, o in (VARIANTS if devname == "mps" else VARIANTS[:1]):
            run(model, cache, B, o) if ref is None else None   # warm up once per (dev, B)
            tps, ms, hist = run(model, cache, B, o)
            ref = ref or hist
            same = sum(a == b for a, b in zip(hist, ref)) / len(ref)
            print(f"{devname} {dt} B={B} | {name:50s} | {tps:7.1f} tok/s | {ms:6.2f} ms/step | steps identical to baseline {same:.0%}", flush=True)
    del model, cache
