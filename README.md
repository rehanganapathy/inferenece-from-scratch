# inference-engine

Phase 1: host Qwen3-0.6B from scratch, add a KV cache, then continuous batching,
behind a FastAPI server that streams tokens over SSE. See `phase-1-plan.md`.

Phase 2, in progress: make the server safe to leave running (track A), then
spend the KV budget better (track B). Done so far: A1 to A5 and A9 (below), and
B1, chunked and batched prefill: a step spends at most `PREFILL_BUDGET` prompt
tokens across all admissions in one forward, so a burst of long prompts no
longer stalls running streams. `make burst` measures it and
`make figures-phase2` draws figure 4.

```
engine/
  config.py     frozen model hyperparameters (the numbers the math refers to)
  weights.py    safetensors -> state dict
  model.py      RMSNorm, RoPE, GQA attention, SwiGLU MLP; naive / prefill / decode in one forward
  cache.py      per-sequence contiguous KV cache (slot pool)
  sched.py      waiting -> running -> finished, step(); continuous and static modes; naive baseline
  sampling.py   greedy, temperature, top-k, top-p, per-row in a batch
  tokenizer.py  tokenizer + incremental detokenization
  server.py     FastAPI, background step loop, SSE streaming
bench/
  harness.py    run a trace, per-token timestamps, JSON out; seqlen and concurrency sweeps
  make_trace.py generates traces/mixed.json (mixed prompt and output lengths, seeded)
  hardware.py   writes HARDWARE.md
figures/        one script per figure, reads bench/results/*.json
tests/          HF parity, cache == naive, batched == single-request oracle, server e2e
```

## Setup

```
make install            # uv sync
make test-fast          # no download: tiny random-init model, CPU, a few seconds
make test               # everything; downloads Qwen/Qwen3-0.6B on first run
make lint               # ruff + mypy
```

Env: `DEVICE` (cuda / mps / cpu, auto), `DTYPE` (bf16 / fp16 / fp32; bf16 on CUDA,
fp16 on MPS, fp32 on CPU), `MODEL_DIR` (local checkpoint dir, otherwise HF cache).

## Serve

```
make serve
curl -N localhost:8000/generate -d '{"prompt":"Explain KV caching.","max_tokens":128,"chat":true}'
curl -N localhost:8000/v1/chat/completions -d '{"messages":[{"role":"user","content":"hi"}],"stream":true}'
curl localhost:8000/stats
```

`MAX_BATCH` (default 32) and `MAX_LEN` (default 2048) size the KV pool:
`2 * layers * kv_heads * head_dim * bytes` per token per slot, about 112 KB in bf16.
`make serve` binds 127.0.0.1; `make serve HOST=0.0.0.0` to expose it.

Every setting is read once, in `engine.server.Settings.from_env`:

| Env | Default | |
|---|---|---|
| `PREFILL_BUDGET` | 512 | prompt tokens per step, chunked across admissions in one forward (0 = whole prompts) |
| `MAX_QUEUE` | 256 | waiting requests before new ones get 429 + `Retry-After` |
| `MAX_QUEUE_WAIT_S` | 60 | a request not admitted by then ends with `finish_reason: "timeout"` (0 = off) |
| `MAX_REQUEST_S` | 600 | same, for total time (0 = off) |
| `MAX_STEP_FAILURES` | 5 | consecutive failed decode steps before the engine reports unhealthy |
| `EXIT_ON_FATAL` | 0 | send ourselves SIGTERM when unhealthy, for a supervisor to restart |

Failure behaviour: bad input is a 4xx before anything is queued. A step that
raises ends the running requests with `finish_reason: "error"` and frees their
slots; the loop carries on. A failed prefill fails only its own request. A client
that disconnects is cancelled and its slot is free by the next step. `/health`
returns 503 once the engine is unhealthy, and `/stats` reports counters only, so
memory stays flat however long the server runs.

## Benchmark

The three headline runs are the same command with the mode swapped:

```
make bench-naive
make bench-static
make bench-continuous
```

`make sweep` runs concurrency 1..64 for all three configurations, `make seqlen`
runs the single-request sequence-length sweep, and `make figures` produces all
three plots into `figures/out/`, running whatever benchmarks are missing first.
`make hardware` records the exact GPU and library versions to `HARDWARE.md`.

## Correctness gates

- `test_hf_parity_naive_greedy`: our forward pass vs HF `generate`, greedy, 64 tokens.
- `test_cached_matches_naive`: the KV cache path must reproduce the naive path exactly.
- `test_batched_matches_single`: every request in a mixed batch (continuous and
  static) must match the single-request oracle token for token.
- `test_concurrent_streams_are_all_correct`: 12 concurrent SSE streams through the server.

Tests run in fp32 by default so token-ID comparisons are exact across kernel
shapes; set `DTYPE=bf16` on a GPU to run them fast.

Two tiers. Tests marked `weights` need the checkpoint. Everything else
(`tests/test_fast_*.py`, most of `test_units.py`) runs on a 2-layer random-init
Qwen3 and a byte-level tokenizer from `tests/tiny.py`. The exact gates hold for
any weights, so the fast tier repeats them, and adds the failure paths: bad
input, a raising step, disconnects (through a real uvicorn socket), overload
and deadlines. CI (`.github/workflows/ci.yml`) runs lint and the fast tier on
every push and the `weights` tier weekly or on demand.
