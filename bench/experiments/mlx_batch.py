import time, os, sys
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
model, tok = load("Qwen/Qwen3-0.6B")
base = tok.encode(open(os.path.join(os.path.dirname(__file__), "pld.py")).read())
L, STEPS = 150, 120
def run(B):
    prompts = mx.array([base[i * 7:i * 7 + L] for i in range(B)])
    cache = make_prompt_cache(model)
    t0 = time.perf_counter()
    cur = mx.argmax(model(prompts, cache=cache)[:, -1, :], axis=-1); mx.eval(cur)
    tp = time.perf_counter() - t0
    hist = [cur.tolist()]
    t0 = time.perf_counter()
    for _ in range(STEPS):
        cur = mx.argmax(model(cur[:, None], cache=cache)[:, -1, :], axis=-1)
        hist.append(cur.tolist())          # forces eval + readback every step, as a server must
    dt = time.perf_counter() - t0
    return B * STEPS / dt, 1000 * dt / STEPS, B * L / tp, hist
for B in (1, 8, 32):
    run(B); tps, ms, pre, hist = run(B)
    print(f"MLX bf16 B={B:2d} | decode {tps:7.1f} tok/s | {ms:6.2f} ms/step | prefill {pre:7.0f} tok/s | peak {mx.get_peak_memory()/1e9:.2f} GB", flush=True)
    if B == 8: print("first 12 tokens row0:", [h[0] for h in hist[:12]])

# --- cost of writing one position per step into a preallocated pool ---
def bench_write(B, max_len, ragged, n=200):
    pool = mx.zeros((B, 8, max_len, 128), dtype=mx.float16); mx.eval(pool)
    k = mx.random.normal((B, 8, 128)).astype(mx.float16); mx.eval(k)
    rows = mx.arange(B)
    t0 = time.perf_counter()
    for s in range(n):
        if ragged:
            pos = mx.array([(100 + s + 3 * i) % max_len for i in range(B)])
            pool[rows, :, pos] = k
        else:
            pool[:, :, 100 + s] = k
        mx.eval(pool)
    return 1e6 * (time.perf_counter() - t0) / n
for ragged in (False, True):
    for max_len in (256, 2048):
        us = bench_write(32, max_len, ragged)
        print(f"pool write B=32 max_len={max_len:4d} {'per-row positions' if ragged else 'same position   '} | {us:8.1f} us per write | pool {32*8*max_len*128*2/1e6:.0f} MB", flush=True)
