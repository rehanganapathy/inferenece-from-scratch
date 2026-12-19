import time, os, torch
from engine.cache import KVPool
from engine.config import QWEN3_0_6B as CFG, pick_dtype
from engine.model import Qwen3
from engine.tokenizer import load_tokenizer
from engine.weights import resolve_model_dir
mdir = resolve_model_dir(CFG); tok = load_tokenizer(mdir); dev = torch.device("mps"); dtype = pick_dtype(dev, "fp16")
model = Qwen3.from_pretrained(CFG, dev, dtype, str(mdir)); cache = KVPool(CFG, 32, 512, dev, dtype)
base = tok.encode(open(os.path.join(os.path.dirname(__file__), "pld.py")).read())
L, STEPS = 150, 120
def run(B):
    toks = []
    torch.mps.synchronize(); t0 = time.perf_counter()
    for i in range(B):
        ids = torch.tensor([base[i * 7:i * 7 + L]], device=dev); pos = torch.arange(L, device=dev)[None]
        toks.append(int(model(ids, pos, cache, slice(i, i + 1)).argmax(-1).item()))
    tp = time.perf_counter() - t0
    hist = [toks]; cur = torch.tensor([[t] for t in toks], device=dev)
    t0 = time.perf_counter()
    for s in range(STEPS):
        pos = torch.full((B, 1), L + s, device=dev)
        row = model(cur, pos, cache, slice(0, B)).argmax(-1).tolist(); hist.append(row)
        cur = torch.tensor([[t] for t in row], device=dev)
    dt = time.perf_counter() - t0
    return B * STEPS / dt, 1000 * dt / STEPS, B * L / tp, hist
for B in (1, 8, 32):
    run(B); tps, ms, pre, hist = run(B)
    print(f"torch MPS fp16 B={B:2d} | decode {tps:7.1f} tok/s | {ms:6.2f} ms/step | prefill {pre:7.0f} tok/s (one request per forward)", flush=True)
    if B == 8: print("first 12 tokens row0:", [h[0] for h in hist[:12]])
