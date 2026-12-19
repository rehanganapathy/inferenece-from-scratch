import time, sys, os
import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler
model, tok = load("Qwen/Qwen3-0.6B")
text = open(os.path.join(os.path.dirname(__file__), "pld.py")).read()
ids = tok.encode(text)[:150]
def run(m, label):
    for _ in range(2):
        last = None
        for r in stream_generate(m, tok, ids, max_tokens=120, sampler=make_sampler(temp=0.0)):
            last = r
    print(f"{label}: prompt {last.prompt_tokens} tok, prefill {last.prompt_tps:.0f} tok/s, decode {last.generation_tps:.1f} tok/s, peak {last.peak_memory:.2f} GB", flush=True)
import mlx_lm, mlx
print("mlx", getattr(mx, "__version__", "?"), "mlx_lm", mlx_lm.__version__)
dt = {str(v.dtype) for _, v in __import__("mlx.utils", fromlist=["tree_flatten"]).tree_flatten(model.parameters())}
print("weight dtypes", dt)
run(model, "MLX as loaded")
