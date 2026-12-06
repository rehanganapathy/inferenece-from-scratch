"""Request queue, running set, step().

    waiting --admit--> prefilling --prompt done--> running --EOS / max_tokens--> finished

`step()` runs one decode pass over the running set, admits from waiting into
free slots, then runs one batched prefill pass. Requests join and leave the
batch mid-flight. No preemption.

Prefill is chunked and batched. Each step spends at most `prefill_budget`
prompt tokens, handed out first-in first-out across the prefilling requests,
and all of the step's chunks go through a single forward, padded to the longest
chunk. A long prompt therefore takes several steps, and running streams keep
producing a token every step instead of stalling behind it. `prefill_budget=None`
prefills whole prompts, still batched into one forward.

Slot layout: the running set always holds slots [0, B), so decode reads a view
of the pool. Prefilling requests hold slots at B and above; on finishing its
prompt a request is moved (or swapped with another prefilling request) into
slot B and joins the decode set.

`mode="static"` reproduces static batching: admit only when the running set is
empty, so a batch finishes when its longest sequence finishes and slots sit idle
in between. Same code, one branch, so the two are directly comparable.

`NaiveScheduler` is the no-cache baseline behind the same interface: one request
at a time, every token recomputes the whole prefix.

Long-running use (the server) needs three more things than the benchmark:

  * `cancel(req)` for clients that go away, and per-request deadlines, both
    applied at the top of the next step, on the step thread.
  * `max_waiting` bounds the queue; `add` raises `QueueFull` past it.
  * `keep_history=False` keeps counters and a ring of recent steps instead of
    every StepStats and every finished Request.

Every request ends with exactly one `emit(None)` and a `finish_reason` of stop,
length, cancelled, timeout or error.
"""

from __future__ import annotations

import itertools
import logging
import threading
import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import torch

from .cache import KVPool
from .model import Qwen3
from .sampling import SamplingParams, sample

log = logging.getLogger(__name__)

OnToken = Callable[["Request", int | None], None]  # None => finished


class QueueFull(RuntimeError):
    """The waiting queue is at `max_waiting`. The server maps this to 429."""


@dataclass
class Request:
    prompt_ids: list[int]
    max_new_tokens: int
    sampling: SamplingParams = SamplingParams()
    ignore_eos: bool = False
    on_token: OnToken | None = None
    id: int = field(default_factory=itertools.count().__next__)

    output_ids: list[int] = field(default_factory=list)
    token_times: list[float] = field(default_factory=list)
    t_submit: float = 0.0
    t_admit: float = 0.0
    t_finish: float = 0.0
    slot: int | None = None
    finish_reason: str | None = None
    error: str | None = None
    queue_deadline: float | None = None   # perf_counter; give up if not admitted by then
    deadline: float | None = None         # perf_counter; give up if not finished by then
    cancel_requested: bool = field(default=False, repr=False)
    n_prefilled: int = 0                  # prompt positions whose K/V are in the slot

    @property
    def finished(self) -> bool:
        return self.finish_reason is not None

    @property
    def seq_len(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)

    def emit(self, tok: int | None) -> None:
        if self.on_token:
            self.on_token(self, tok)


@dataclass
class StepStats:
    t: float
    running: int          # sequences in the decode pass this step
    waiting: int
    admitted: int
    tokens: int           # tokens produced this step (decode + prefill first tokens)
    max_slots: int
    prefill_tokens: int = 0   # prompt tokens processed this step
    prefilling: int = 0       # requests holding a slot, still in prefill, after this step

    @property
    def occupancy(self) -> float:
        return self.running / self.max_slots


class Scheduler:
    def __init__(
        self,
        model: Qwen3,
        cache: KVPool,
        max_batch_size: int | None = None,
        mode: Literal["continuous", "static"] = "continuous",
        eos_ids: tuple[int, ...] | None = None,
        seed: int = 0,
        keep_history: bool = True,
        history_size: int = 1024,
        max_waiting: int | None = None,
        prefill_budget: int | None = None,
    ):
        self.model = model
        self.cache = cache
        self.max_batch_size = min(max_batch_size or cache.num_slots, cache.num_slots)
        self.mode = mode
        self.eos_ids = eos_ids if eos_ids is not None else model.cfg.eos_token_ids
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.prefilling: list[Request] = []
        if prefill_budget is not None and prefill_budget < 1:
            raise ValueError("prefill_budget must be >= 1 or None")
        self.prefill_budget = prefill_budget
        # The benchmark reads every finished request and every step. A server
        # cannot keep either forever: it keeps counters and the last few steps.
        self.keep_history = keep_history
        self.finished: list[Request] = []
        self.stats: list[StepStats] | deque[StepStats] = [] if keep_history else deque(maxlen=history_size)
        self.max_waiting = max_waiting
        self.n_steps = 0
        self.n_tokens = 0
        self.finish_counts: Counter[str] = Counter()
        self.lock = threading.Lock()
        self.gen = torch.Generator(device=model.device).manual_seed(seed)

    # --- queue --------------------------------------------------------------

    def add(self, req: Request) -> Request:
        _validate(req)
        if len(req.prompt_ids) + req.max_new_tokens > self.cache.max_len:
            raise ValueError(
                f"prompt {len(req.prompt_ids)} + max_new_tokens {req.max_new_tokens} "
                f"exceeds slot length {self.cache.max_len}"
            )
        req.t_submit = time.perf_counter()
        with self.lock:
            if self.max_waiting is not None and len(self.waiting) >= self.max_waiting:
                raise QueueFull(f"{len(self.waiting)} requests waiting")
            self.waiting.append(req)
        return req

    def cancel(self, req: Request) -> None:
        """Ask for `req` to end. Safe from any thread; takes effect at the top of
        the next step, which frees its slot and emits its final None."""
        req.cancel_requested = True

    def has_work(self) -> bool:
        return bool(self.running or self.prefilling or self.waiting)

    @property
    def n_finished(self) -> int:
        return sum(self.finish_counts.values())

    def fail_running(self, error: str, reason: str = "error") -> int:
        """End every running request with `reason` and free its slot. For the
        server after a step raised: the batch state is suspect, the pool is not."""
        n = 0
        for req in self.running + self.prefilling:
            if not req.finished:
                req.finish_reason, req.error = reason, error
                n += 1
        self._drop_prefilling()
        self._retire()
        return n

    def fail_waiting(self, error: str, reason: str = "error") -> int:
        with self.lock:
            drained = list(self.waiting)
            self.waiting.clear()
        for req in drained:
            req.finish_reason, req.error = reason, error
            self._finish(req)
        return len(drained)

    # --- step ---------------------------------------------------------------

    @torch.no_grad()
    def step(self) -> StepStats:
        self._sweep(time.perf_counter())
        n_running = len(self.running)
        tokens = 0
        if self.running:
            tokens += self._decode(self.running)
            self._retire()
        self._admit()
        admitted, prefill_tokens = self._prefill_step()
        tokens += admitted
        self._retire()
        st = StepStats(
            t=time.perf_counter(), running=n_running, waiting=len(self.waiting),
            admitted=admitted, tokens=tokens, max_slots=self.max_batch_size,
            prefill_tokens=prefill_tokens, prefilling=len(self.prefilling),
        )
        self.stats.append(st)
        self.n_steps += 1
        self.n_tokens += tokens
        return st

    def _sweep(self, now: float) -> None:
        """Apply cancellations and deadlines before any compute is spent."""
        for req in self.running + self.prefilling:
            if req.finished:
                continue
            if req.cancel_requested:
                req.finish_reason = "cancelled"
            elif req.deadline is not None and now > req.deadline:
                req.finish_reason, req.error = "timeout", "request deadline exceeded"
        self._drop_prefilling()
        if any(r.finished for r in self.running):
            self._retire()
        dropped: list[Request] = []
        with self.lock:
            if any(_expired(r, now) for r in self.waiting):
                keep: deque[Request] = deque()
                for r in self.waiting:
                    (dropped if _expired(r, now) else keep).append(r)
                self.waiting = keep
        for req in dropped:
            if req.cancel_requested:
                req.finish_reason = "cancelled"
            else:
                req.finish_reason, req.error = "timeout", "timed out waiting for a slot"
            self._finish(req)

    def _admit(self) -> None:
        """Waiting -> prefilling: take a slot. No compute happens here."""
        if self.mode == "static" and (self.running or self.prefilling):
            return
        while len(self.running) + len(self.prefilling) < self.max_batch_size and self.cache.num_free:
            with self.lock:
                if not self.waiting:
                    break
                req = self.waiting.popleft()
            req.slot = self.cache.alloc()
            req.t_admit = time.perf_counter()
            req.n_prefilled = 0
            self.prefilling.append(req)

    def _prefill_step(self) -> tuple[int, int]:
        """One forward over this step's prompt chunks. Returns (requests that
        finished their prompt and joined the decode set, prompt tokens run)."""
        if not self.prefilling:
            return 0, 0
        budget = self.prefill_budget if self.prefill_budget is not None else 1 << 62
        rows: list[tuple[Request, int, int]] = []     # (req, start, length)
        for req in self.prefilling:                   # FIFO: the oldest finishes first
            if budget <= 0:
                break
            n = min(len(req.prompt_ids) - req.n_prefilled, budget)
            rows.append((req, req.n_prefilled, n))
            budget -= n
        try:
            logits = self._prefill_forward(rows)
        except Exception as e:
            # A failed prefill (an odd shape, an OOM on a huge batch) fails the
            # requests in it, not the decode set.
            log.exception("prefill failed for requests %s", [r.id for r, _, _ in rows])
            for req, _, _ in rows:
                req.finish_reason, req.error = "error", f"prefill failed: {e!r}"
            self._drop_prefilling()
            return 0, 0
        done = []
        for b, (req, start, n) in enumerate(rows):
            req.n_prefilled = start + n
            if req.n_prefilled == len(req.prompt_ids):
                done.append(b)
        if done:
            toks = sample(logits[done], [rows[b][0].sampling for b in done], self.gen).tolist()
            for b, tok in zip(done, toks):
                req = rows[b][0]
                self.prefilling.remove(req)
                self._promote(req)
                self._append(req, tok)
        return len(done), sum(n for _, _, n in rows)

    def _prefill_forward(self, rows: list[tuple[Request, int, int]]) -> torch.Tensor:
        """[B, T] padded chunks -> logits at each row's last real position.

        Padding repeats past a row's chunk at the following positions (capped at
        the slot's last position), so it writes junk K/V only where the next
        chunk or decode will write before anyone reads."""
        dev = self.model.device
        T = max(n for _, _, n in rows)
        last = self.cache.max_len - 1
        ids, pos = [], []
        for req, start, n in rows:
            ids.append(req.prompt_ids[start:start + n] + [self.model.cfg.pad_token_id] * (T - n))
            pos.append([min(p, last) for p in range(start, start + T)])
        slots: torch.Tensor | slice
        if len(rows) == 1:
            s0 = _slot(rows[0][0])
            slots = slice(s0, s0 + 1)
        else:
            slots = torch.tensor([_slot(r) for r, _, _ in rows], device=dev)
        return self.model(
            torch.tensor(ids, device=dev), torch.tensor(pos, device=dev), self.cache, slots,
            logits_at=torch.tensor([n - 1 for _, _, n in rows], device=dev),
            kv_len=max(start + n for _, start, n in rows),
        )

    def _promote(self, req: Request) -> None:
        """Move a request whose prompt is fully cached into slot len(running)."""
        target = len(self.running)
        slot = _slot(req)
        if slot != target:
            holder = next((r for r in self.prefilling if r.slot == target), None)
            if holder is None:
                self.cache.move(slot, target, req.n_prefilled)
            else:
                self.cache.swap(slot, req.n_prefilled, target, holder.n_prefilled)
                holder.slot = slot
            req.slot = target
        self.running.append(req)

    def _drop_prefilling(self) -> None:
        """Release and finish prefilling requests that have a finish_reason."""
        if not any(r.finished for r in self.prefilling):
            return
        keep = []
        for req in self.prefilling:
            if req.finished:
                self.cache.release(_slot(req))
                req.slot = None
                self._finish(req)
            else:
                keep.append(req)
        self.prefilling = keep

    def _decode(self, batch: list[Request]) -> int:
        dev = self.model.device
        # _retire keeps the running set on slots [0, B), in order, so attention
        # reads a view of the pool rather than gathering it.
        assert all(r.slot == i for i, r in enumerate(batch))
        ids = torch.tensor([[r.output_ids[-1]] for r in batch], device=dev)
        pos = torch.tensor([[r.seq_len - 1] for r in batch], device=dev)
        kv_len = max(r.seq_len for r in batch)
        logits = self.model(ids, pos, self.cache, slice(0, len(batch)), kv_len=kv_len)
        toks = sample(logits, [r.sampling for r in batch], self.gen).tolist()
        for req, tok in zip(batch, toks):
            self._append(req, tok)
        return len(batch)

    def _append(self, req: Request, tok: int) -> None:
        req.output_ids.append(tok)
        req.token_times.append(time.perf_counter())
        req.emit(tok)
        if not req.ignore_eos and tok in self.eos_ids:
            req.finish_reason = "stop"
        elif len(req.output_ids) >= req.max_new_tokens:
            req.finish_reason = "length"

    def _finish(self, req: Request) -> None:
        req.t_finish = time.perf_counter()
        assert req.finish_reason is not None
        self.finish_counts[req.finish_reason] += 1
        if self.keep_history:
            self.finished.append(req)
        req.emit(None)

    def _retire(self) -> None:
        still = []
        for req in self.running:
            if req.finished:
                self.cache.release(_slot(req))
                req.slot = None
                self._finish(req)
            else:
                still.append(req)
        # Pack survivors into slots [0, B). Slots below i are held by earlier
        # survivors, so slot i is free whenever req.slot > i. Only the positions
        # already written move: the newest token's K/V lands on the next decode.
        still.sort(key=_slot)
        for i, req in enumerate(still):
            if req.slot != i:
                self.cache.move(_slot(req), i, req.seq_len - 1)
                req.slot = i
        self.running = still


def _slot(req: Request) -> int:
    assert req.slot is not None, f"request {req.id} holds no slot"
    return req.slot


def _validate(req: Request) -> None:
    if not req.prompt_ids:
        raise ValueError("prompt is empty: it must encode to at least one token")
    if req.max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")


def _expired(req: Request, now: float) -> bool:
    return req.cancel_requested or (req.queue_deadline is not None and now > req.queue_deadline) \
        or (req.deadline is not None and now > req.deadline)


class NaiveScheduler:
    """Week 1 baseline: no KV cache, one request at a time. Same interface."""

    def __init__(self, model: Qwen3, eos_ids: tuple[int, ...] | None = None, seed: int = 0):
        self.model = model
        self.eos_ids = eos_ids if eos_ids is not None else model.cfg.eos_token_ids
        self.max_batch_size = 1
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.finished: list[Request] = []
        self.stats: list[StepStats] = []
        self.lock = threading.Lock()
        self.gen = torch.Generator(device=model.device).manual_seed(seed)

    def add(self, req: Request) -> Request:
        _validate(req)
        req.t_submit = time.perf_counter()
        with self.lock:
            self.waiting.append(req)
        return req

    def has_work(self) -> bool:
        return bool(self.running or self.waiting)

    @torch.no_grad()
    def step(self) -> StepStats:
        admitted = 0
        if not self.running:
            with self.lock:
                req = self.waiting.popleft() if self.waiting else None
            if req is None:
                st = StepStats(time.perf_counter(), 0, 0, 0, 0, 1)
                self.stats.append(st)
                return st
            req.t_admit = time.perf_counter()
            self.running = [req]
            admitted = 1
        req = self.running[0]
        ids = req.prompt_ids + req.output_ids
        dev = self.model.device
        x = torch.tensor([ids], device=dev)
        pos = torch.arange(len(ids), device=dev)[None]
        logits = self.model(x, pos)
        tok = int(sample(logits, [req.sampling], self.gen).item())
        req.output_ids.append(tok)
        req.token_times.append(time.perf_counter())
        req.emit(tok)
        if not req.ignore_eos and tok in self.eos_ids:
            req.finish_reason = "stop"
        elif len(req.output_ids) >= req.max_new_tokens:
            req.finish_reason = "length"
        if req.finished:
            req.t_finish = time.perf_counter()
            self.finished.append(req)
            self.running = []
            req.emit(None)
        st = StepStats(time.perf_counter(), 1, len(self.waiting), admitted, 1, 1)
        self.stats.append(st)
        return st
