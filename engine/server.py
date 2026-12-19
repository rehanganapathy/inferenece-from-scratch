"""FastAPI front end.

One background task drives `Scheduler.step()` in a tight loop on a dedicated
worker thread so the event loop stays free to push SSE chunks. Handlers encode
the prompt in a thread pool (the tokenizer is pure Python), enqueue a Request,
then `async for` over that request's queue and yield SSE events.

    POST /generate              raw prompt, SSE stream of text deltas
    POST /v1/chat/completions   OpenAI-style, stream=true or false
    GET  /                      chat UI (engine/static/index.html)
    GET  /health, /stats

Failure handling:
  * bad input is a 4xx before anything is queued;
  * a full queue is a 429 with Retry-After;
  * a step that raises ends the running requests with finish_reason "error"
    and the loop carries on; `max_step_failures` in a row marks the engine
    unhealthy (/health 503, new requests 503);
  * a client that disconnects cancels its request, freeing the slot next step.

Run:  uvicorn engine.server:app --host 127.0.0.1 --port 8000
Env:  see `Settings`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from .cache import PagedKVCache
from .config import QWEN3_0_6B, ModelConfig, pick_device, pick_dtype
from .model import Qwen3
from .sampling import SamplingParams
from .sched import QueueFull, Request, Scheduler
from .tokenizer import IncrementalDetokenizer, load_tokenizer
from .weights import resolve_model_dir

log = logging.getLogger(__name__)


def _env(name: str, default: str | None) -> str | None:
    v = os.environ.get(name)
    return v if v not in (None, "") else default


def _opt_float(v: str | None) -> float | None:
    return float(v) if v is not None and float(v) > 0 else None


@dataclass
class Settings:
    """Every knob the server reads, in one place. `from_env` is the only reader
    of the environment; tests build one directly."""

    model_dir: str | None = None
    device: str | None = None                 # cuda / mps / cpu; auto when None
    dtype: str | None = None                  # bf16 / fp16 / fp32; per-device default when None
    max_batch: int = 32                       # maximum concurrent active sequences
    max_len: int = 2048                       # maximum sequence length: prompt + max_tokens
    block_size: int = 16                      # KV tokens per paged block
    num_blocks: int | None = None             # total KV blocks; None => max_batch * ceil(max_len / block_size)
    prefill_budget: int | None = 512          # prompt tokens per step; None = whole prompts
    max_queue: int = 256                      # waiting requests before 429
    max_queue_wait_s: float | None = 60.0     # give up if not admitted within this
    max_request_s: float | None = 600.0       # give up if not finished within this
    max_step_failures: int = 5                # consecutive raised steps before unhealthy
    exit_on_fatal: bool = False               # SIGTERM ourselves when unhealthy, for a supervisor

    @classmethod
    def from_env(cls) -> Settings:
        d = cls()
        nb = _env("NUM_BLOCKS", None)
        return cls(
            model_dir=_env("MODEL_DIR", None),
            device=_env("DEVICE", None),
            dtype=_env("DTYPE", None),
            max_batch=int(_env("MAX_BATCH", str(d.max_batch))),  # type: ignore[arg-type]
            max_len=int(_env("MAX_LEN", str(d.max_len))),  # type: ignore[arg-type]
            block_size=int(_env("BLOCK_SIZE", str(d.block_size))),  # type: ignore[arg-type]
            num_blocks=int(nb) if nb is not None else None,
            prefill_budget=int(v) if (v := _env("PREFILL_BUDGET", str(d.prefill_budget))) not in (None, "0") else None,
            max_queue=int(_env("MAX_QUEUE", str(d.max_queue))),  # type: ignore[arg-type]
            max_queue_wait_s=_opt_float(_env("MAX_QUEUE_WAIT_S", str(d.max_queue_wait_s))),
            max_request_s=_opt_float(_env("MAX_REQUEST_S", str(d.max_request_s))),
            max_step_failures=int(_env("MAX_STEP_FAILURES", str(d.max_step_failures))),  # type: ignore[arg-type]
            exit_on_fatal=_env("EXIT_ON_FATAL", "0") in ("1", "true", "yes"),
        )


class Overloaded(Exception):
    pass


class Unavailable(Exception):
    pass


@dataclass
class Engine:
    """Model, cache, scheduler, and the loop that steps them.

    `Engine.load(settings)` builds one from a checkpoint. Tests construct it
    directly with a tiny model and tokenizer.
    """

    settings: Settings
    cfg: ModelConfig
    model: Qwen3
    tokenizer: Any
    cache: PagedKVCache = field(init=False)
    sched: Scheduler = field(init=False)

    def __post_init__(self) -> None:
        s = self.settings
        self.device, self.dtype = self.model.device, self.model.dtype
        self.max_batch, self.max_len = s.max_batch, s.max_len
        if s.num_blocks is not None:
            self.cache = PagedKVCache(self.cfg, s.num_blocks, s.block_size, self.device, self.dtype,
                                      max_seq_len=s.max_len)
        else:
            self.cache = PagedKVCache.for_slots(self.cfg, s.max_batch, s.max_len, self.device, self.dtype,
                                                block_size=s.block_size)
        self.sched = Scheduler(self.model, self.cache, s.max_batch, eos_ids=self.cfg.eos_token_ids,
                               keep_history=False, max_waiting=s.max_queue, prefill_budget=s.prefill_budget,
                               max_len=s.max_len)
        self.wake = asyncio.Event()
        self.step_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="step")
        self.tok_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="tok")
        self.steps = 0
        self.step_failures = 0
        self.healthy = True
        self.fatal: str | None = None
        self.t_start = time.perf_counter()

    @classmethod
    def load(cls, settings: Settings | None = None) -> Engine:
        s = settings or Settings.from_env()
        cfg = QWEN3_0_6B
        device = pick_device(s.device)
        dtype = pick_dtype(device, s.dtype)
        model_dir = resolve_model_dir(cfg, s.model_dir)
        return cls(s, cfg, Qwen3.from_pretrained(cfg, device, dtype, str(model_dir)), load_tokenizer(model_dir))

    # --- step loop ------------------------------------------------------------

    async def run_loop(self) -> None:
        """Step while there is work. A step that raises fails the running set,
        not the loop: the KV pool is still sound because every slot is released."""
        loop = asyncio.get_running_loop()
        while True:
            if not self.sched.has_work():
                self.wake.clear()
                await self.wake.wait()
                continue
            try:
                st = await loop.run_in_executor(self.step_pool, self.sched.step)
                if st.running or st.prefill_tokens:
                    self.step_failures = 0
            except Exception as e:
                self.step_failures += 1
                log.exception("step failed (%d in a row)", self.step_failures)
                await loop.run_in_executor(self.step_pool, self.sched.fail_running, f"step failed: {e!r}")
                if self.step_failures >= self.settings.max_step_failures:
                    why = f"{self.step_failures} consecutive step failures, last: {e!r}"
                    self._mark_fatal(why)
                    await loop.run_in_executor(self.step_pool, self.sched.fail_waiting, why)
                    return
            self.steps += 1

    def _mark_fatal(self, why: str) -> None:
        self.healthy = False
        self.fatal = why
        log.critical("engine unhealthy: %s", why)
        if self.settings.exit_on_fatal:
            os.kill(os.getpid(), signal.SIGTERM)

    def loop_done(self, task: asyncio.Task) -> None:
        """A loop that ends other than by cancellation leaves every stream waiting."""
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            self._mark_fatal(f"step loop crashed: {exc!r}")
        elif self.healthy:
            self._mark_fatal("step loop exited")

    # --- requests -------------------------------------------------------------

    async def encode(self, text: str) -> list[int]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self.tok_pool, self.tokenizer.encode, text)

    def submit(self, prompt_ids: list[int], max_new_tokens: int,
               sampling: SamplingParams) -> tuple[Request, asyncio.Queue]:
        """Queue a request. Raises ValueError (bad request), Overloaded or Unavailable."""
        if not self.healthy:
            raise Unavailable(self.fatal or "engine unhealthy")
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[int | None] = asyncio.Queue()

        def on_token(_req: Request, tok: int | None) -> None:
            # Called from the step thread; hop back onto the loop.
            loop.call_soon_threadsafe(q.put_nowait, tok)

        now = time.perf_counter()
        s = self.settings
        req = Request(prompt_ids=prompt_ids, max_new_tokens=max_new_tokens, sampling=sampling, on_token=on_token,
                      queue_deadline=now + s.max_queue_wait_s if s.max_queue_wait_s else None,
                      deadline=now + s.max_request_s if s.max_request_s else None)
        try:
            self.sched.add(req)
        except QueueFull as e:
            raise Overloaded(str(e)) from e
        self.wake.set()
        return req, q

    async def stream_text(self, req: Request, q: asyncio.Queue):
        """Yield (delta_text, token_id) pairs. Detokenizes incrementally, off the loop.

        If the consumer stops early (client disconnect cancels the response task,
        or the generator is closed) the request is cancelled so its slot frees."""
        loop = asyncio.get_running_loop()
        detok = IncrementalDetokenizer(self.tokenizer)
        try:
            while True:
                tok = await q.get()
                if tok is None:
                    tail = detok.flush()
                    if tail:
                        yield tail, None
                    return
                delta = await loop.run_in_executor(self.tok_pool, detok.push, tok)
                if delta:
                    yield delta, tok
        finally:
            if not req.finished:
                self.sched.cancel(req)

    def shutdown(self) -> None:
        self.step_pool.shutdown(wait=False, cancel_futures=True)
        self.tok_pool.shutdown(wait=False, cancel_futures=True)


engine: Engine | None = None
engine_factory: Callable[[], Engine] = Engine.load


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    engine = engine_factory()
    task = asyncio.create_task(engine.run_loop())
    task.add_done_callback(engine.loop_done)
    try:
        yield
    finally:
        task.cancel()
        engine.shutdown()


app = FastAPI(title="inference-engine", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def _validation_error(_request, exc: RequestValidationError):
    # The default handler echoes the offending input back, and a NaN in the body
    # (which json.loads accepts) then fails JSON encoding and becomes a 500.
    errs = [{k: e[k] for k in ("loc", "msg", "type") if k in e} for e in exc.errors()]
    return JSONResponse({"detail": errs}, status_code=422)


def sse(obj: Any) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


def _params(temperature: float, top_k: int, top_p: float) -> SamplingParams:
    return SamplingParams(temperature=temperature, top_k=top_k, top_p=top_p)


def _engine() -> Engine:
    if engine is None:
        raise HTTPException(503, "engine not started")
    return engine


def _check(prompt_len: int, max_tokens: int) -> None:
    eng = _engine()
    if prompt_len == 0:
        raise HTTPException(400, "prompt is empty: it must encode to at least one token")
    if prompt_len + max_tokens > eng.max_len:
        raise HTTPException(400, f"prompt ({prompt_len}) + max_tokens ({max_tokens}) > MAX_LEN ({eng.max_len})")


def _render_chat(messages: list[dict], enable_thinking: bool) -> str:
    try:
        return _engine().tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
    except Exception as e:   # template errors are input errors: jinja raises its own types
        raise HTTPException(400, f"chat template: {e}") from e


def _submit(ids: list[int], max_tokens: int, sampling: SamplingParams) -> tuple[Request, asyncio.Queue]:
    """Validate and queue, mapping engine errors to HTTP status codes."""
    eng = _engine()
    _check(len(ids), max_tokens)
    try:
        return eng.submit(ids, max_tokens, sampling)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except Overloaded as e:
        raise HTTPException(429, f"server busy: {e}", headers={"Retry-After": "1"}) from e
    except Unavailable as e:
        raise HTTPException(503, f"engine unavailable: {e}") from e


def _done_info(req: Request) -> dict:
    info: dict[str, Any] = {"finish_reason": req.finish_reason}
    if req.error:
        info["error"] = req.error
    return info


# Sampling bounds shared by both routes. top_p of 0 keeps nothing; NaN fails the
# comparisons, so these also reject it.
def Temperature() -> Any:
    return Field(0.0, ge=0.0, le=2.0)


def TopK() -> Any:
    return Field(0, ge=0)


def TopP() -> Any:
    return Field(1.0, gt=0.0, le=1.0)


# --- /generate ---------------------------------------------------------------


class GenerateBody(BaseModel):
    prompt: str
    max_tokens: int = Field(128, ge=1)
    temperature: float = Temperature()
    top_k: int = TopK()
    top_p: float = TopP()
    chat: bool = False  # wrap the prompt in the chat template


@app.post("/generate")
async def generate(body: GenerateBody):
    eng = _engine()
    text = body.prompt
    if body.chat:
        text = _render_chat([{"role": "user", "content": body.prompt}], enable_thinking=False)
    ids = await eng.encode(text)
    req, q = _submit(ids, body.max_tokens, _params(body.temperature, body.top_k, body.top_p))

    async def events():
        async for delta, tok in eng.stream_text(req, q):
            yield sse({"text": delta, "token_id": tok})
        yield sse({"done": True, **_done_info(req),
                   "usage": {"prompt_tokens": len(ids), "completion_tokens": len(req.output_ids)}})
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# --- /v1/chat/completions ----------------------------------------------------


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str


class ChatBody(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1)
    model: str = QWEN3_0_6B.name
    max_tokens: int = Field(256, ge=1)
    temperature: float = Temperature()
    top_k: int = TopK()
    top_p: float = TopP()
    stream: bool = False
    enable_thinking: bool = False


@app.post("/v1/chat/completions")
async def chat_completions(body: ChatBody):
    eng = _engine()
    text = _render_chat([m.model_dump() for m in body.messages], body.enable_thinking)
    ids = await eng.encode(text)
    req, q = _submit(ids, body.max_tokens, _params(body.temperature, body.top_k, body.top_p))
    cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    def chunk(delta: dict, finish: str | None = None) -> dict:
        return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": body.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    if body.stream:
        async def events():
            yield sse(chunk({"role": "assistant", "content": ""}))
            async for delta, _ in eng.stream_text(req, q):
                yield sse(chunk({"content": delta}))
            if req.error:
                yield sse({"error": {"message": req.error, "type": req.finish_reason}})
            yield sse(chunk({}, req.finish_reason))
            yield "data: [DONE]\n\n"
        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    parts = [delta async for delta, _ in eng.stream_text(req, q)]
    if req.finish_reason in ("error", "timeout"):
        return JSONResponse({"error": {"message": req.error, "type": req.finish_reason}},
                            status_code=500 if req.finish_reason == "error" else 504)
    return {"id": cid, "object": "chat.completion", "created": created, "model": body.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(parts)},
                         "finish_reason": req.finish_reason}],
            "usage": {"prompt_tokens": len(ids), "completion_tokens": len(req.output_ids),
                      "total_tokens": len(ids) + len(req.output_ids)}}


# --- introspection -----------------------------------------------------------


UI_PATH = Path(__file__).parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
async def ui():
    return FileResponse(UI_PATH, media_type="text/html")


@app.get("/health")
async def health():
    if engine is None or not engine.healthy:
        return JSONResponse({"ok": False, "error": engine.fatal if engine else "not started"}, status_code=503)
    return {"ok": True}


@app.get("/stats")
async def stats():
    eng = _engine()
    s = eng.sched
    elapsed = time.perf_counter() - eng.t_start
    return {
        "device": str(eng.device), "dtype": str(eng.dtype),
        "max_batch": eng.max_batch, "max_len": eng.max_len, "max_queue": eng.settings.max_queue,
        "kv_pool_gb": round(eng.cache.nbytes() / 1e9, 3),
        "block_size": eng.cache.block_size,
        "num_blocks": eng.cache.num_blocks,
        "free_blocks": eng.cache.num_free,
        "kv_utilization": round(eng.cache.num_used / max(eng.cache.num_blocks, 1), 4),
        "preemptions": s.n_preemptions,
        "prefill_budget": eng.settings.prefill_budget,
        "running": len(s.running), "prefilling": len(s.prefilling), "waiting": len(s.waiting),
        "finished": s.n_finished,
        "finish_reasons": dict(s.finish_counts),
        "tokens": s.n_tokens,
        "free_slots": eng.max_batch - len(s.running) - len(s.prefilling),
        "steps": eng.steps, "steps_per_sec": round(eng.steps / max(elapsed, 1e-9), 2),
        "healthy": eng.healthy, "uptime_s": round(elapsed, 1),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("engine.server:app", host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))
