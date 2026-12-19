# Experiments

One-off measurement scripts behind the numbers in the phase 2 plan. They are not
part of the benchmark harness and `make figures` does not use them. All of them
use the engine unmodified.

Run from the repo root. Results print to stdout.

| Script | What it measures | Run |
|---|---|---|
| `pld.py` | Prompt-lookup speculative decoding: speedup, tokens per forward and acceptance on four prompts at k = 5, 10, 20, checked against `generate_cached` | `uv run python bench/experiments/pld.py` |
| `mac.py` | Decode-step ablations on MPS (fp32, fp16) and a CPU baseline at batch 1 and 8 | `uv run python bench/experiments/mac.py` |
| `torch_batch.py` | This engine on MPS fp16 at batch 1, 8, 32, equal-length prompts | `uv run python bench/experiments/torch_batch.py` |
| `mlx_ref.py` | mlx-lm on the same checkpoint, batch 1 | needs `mlx-lm`, see below |
| `mlx_batch.py` | mlx-lm at batch 1, 8, 32, then write timings into a preallocated MLX array | needs `mlx-lm`, see below |

The two MLX scripts need `mlx-lm`, which is not a project dependency. Use a
separate environment so the project's `.venv` stays as locked:

```
uv venv /tmp/mlxenv --python 3.12
uv pip install --python /tmp/mlxenv/bin/python mlx-lm
/tmp/mlxenv/bin/python bench/experiments/mlx_batch.py
```

Notes:

- `mac.py`, `mlx_ref.py`, `mlx_batch.py` and `torch_batch.py` read `pld.py` as
  their prompt text, so keep the files together.
- `mac.py` and `torch_batch.py` are hardcoded to MPS. `pld.py` follows `DEVICE`
  and `DTYPE` and defaults to fp32 so the exact-match check is meaningful.
- Numbers are single runs after a warm-up. Differences of a few percent are noise.
