"""Request queue, running set, and unified ragged paged scheduler.

    waiting --admit--> prefilling --prompt done--> running --EOS / max_tokens--> finished
                            ^                         |
                            |_______ preempt _________|  (on KV block exhaustion)

`step()` packs all active decode tokens (1 per running sequence) and up to
`prefill_budget` prompt/recompute tokens into a SINGLE flattened 1D ragged
forward pass with zero padding. Model weights are read once per step even when
decode and chunked prefill overlap, and `lm_head` only runs on sequences that
emit a token this step.

KV memory is managed in fixed-size blocks (`PagedKVCache`). Sequences allocate
blocks on demand as they grow and return them immediately on finish or
preemption—no contiguous `max_len` reservation and no KV copies on retirement.
If a running sequence crosses a block boundary when the pool is full, the
newest active sequence is preempted (LIFO recomputation) and placed at the
front of `waiting` with its generated `output_ids` preserved.

`mode="static"` reproduces static batching: admit only when no sequence is
active, so a batch drains before the next batch enters.

`NaiveScheduler` is the no-cache baseline behind the same interface: one request
at a time, every token recomputes the whole prefix.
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

from .cache import AttentionMetadata, PagedKVCache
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
    block_table: list[int] = field(default_factory=list)
    n_cached: int = 0                     # tokens of (prompt_ids + output_ids) cached in block_table
    n_preemptions: int = 0
    finish_reason: str | None = None
    error: str | None = None
    queue_deadline: float | None = None   # perf_counter; give up if not admitted by then
    deadline: float | None = None         # perf_counter; give up if not finished by then
    cancel_requested: bool = field(default=False, repr=False)

    @property
    def finished(self) -> bool:
        return self.finish_reason is not None

    @property
    def seq_len(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)

    @property
    def n_prefilled(self) -> int:
        return min(self.n_cached, len(self.prompt_ids))

    def emit(self, tok: int | None) -> None:
        if self.on_token:
            self.on_token(self, tok)


@dataclass
class StepStats:
    t: float
    running: int              # decode sequences in this step
    waiting: int
    admitted: int             # requests that completed their initial prompt this step
    tokens: int               # tokens produced this step (decode + prefill first tokens)
    max_slots: int
    prefill_tokens: int = 0   # prompt / recompute tokens processed this step
    prefilling: int = 0       # requests still in prefill after this step
    blocks_used: int = 0
    num_blocks: int = 0
    preemptions: int = 0

    @property
    def occupancy(self) -> float:
        return self.running / self.max_slots


class Scheduler:
    def __init__(
        self,
        model: Qwen3,
        cache: PagedKVCache,
        max_batch_size: int | None = None,
        mode: Literal["continuous", "static"] = "continuous",
        eos_ids: tuple[int, ...] | None = None,
        seed: int = 0,
        keep_history: bool = True,
        history_size: int = 1024,
        max_waiting: int | None = None,
        prefill_budget: int | None = None,
        max_len: int | None = None,
    ):
        self.model = model
        self.cache = cache
        self.max_batch_size = max_batch_size if max_batch_size is not None else max(1, cache.num_blocks)
        if self.max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")
        cap = min(cache.max_seq_len, cache.capacity_tokens, model.cfg.max_position_embeddings)
        self.max_len = min(max_len, cap) if max_len is not None else cap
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
        self.n_preemptions = 0
        self.finish_counts: Counter[str] = Counter()
        self.lock = threading.Lock()
        self.gen = torch.Generator(device=model.device).manual_seed(seed)

    # --- queue --------------------------------------------------------------

    def add(self, req: Request) -> Request:
        _validate(req)
        total_len = len(req.prompt_ids) + req.max_new_tokens
        if total_len > self.max_len:
            raise ValueError(
                f"prompt {len(req.prompt_ids)} + max_new_tokens {req.max_new_tokens} "
                f"exceeds max_len {self.max_len}"
            )
        if self.cache.blocks_for(total_len) > self.cache.num_blocks:
            raise ValueError(
                f"request requires {self.cache.blocks_for(total_len)} KV blocks, "
                f"pool has {self.cache.num_blocks}"
            )
        req.t_submit = time.perf_counter()
        with self.lock:
            if self.max_waiting is not None and len(self.waiting) >= self.max_waiting:
                raise QueueFull(f"{len(self.waiting)} requests waiting")
            self.waiting.append(req)
        return req

    def cancel(self, req: Request) -> None:
        """Ask for `req` to end. Safe from any thread; takes effect at the top of
        the next step, which frees its blocks and emits its final None."""
        req.cancel_requested = True

    def has_work(self) -> bool:
        return bool(self.running or self.prefilling or self.waiting)

    @property
    def n_finished(self) -> int:
        return sum(self.finish_counts.values())

    def fail_running(self, error: str, reason: str = "error") -> int:
        """End every active request with `reason` and free its blocks. For the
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

        decode_items: list[tuple[Request, int, int]] = []    # (req, start_pos, 1)
        prefill_items: list[tuple[Request, int, int]] = []   # (req, start_pos, n)

        preempted = self._schedule_decode(decode_items)
        budget = self.prefill_budget if self.prefill_budget is not None else 1 << 62
        self._schedule_prefill(prefill_items, budget, allow_admit=not preempted)

        n_running = len(decode_items)
        prefill_tokens = sum(n for _, _, n in prefill_items)
        tokens = 0
        admitted = 0
        if decode_items or prefill_items:
            tokens, admitted = self._execute_step(decode_items, prefill_items)
            self._retire()

        st = StepStats(
            t=time.perf_counter(),
            running=n_running,
            waiting=len(self.waiting),
            admitted=admitted,
            tokens=tokens,
            max_slots=self.max_batch_size,
            prefill_tokens=prefill_tokens,
            prefilling=len(self.prefilling),
            blocks_used=self.cache.num_used,
            num_blocks=self.cache.num_blocks,
            preemptions=self.n_preemptions,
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

    def _preempt(self, req: Request) -> None:
        """Reclaim a sequence's KV blocks and re-queue it at the head of waiting."""
        if req.block_table:
            self.cache.free_blocks(req.block_table)
            req.block_table.clear()
        req.n_cached = 0
        req.n_preemptions += 1
        self.n_preemptions += 1
        with self.lock:
            self.waiting.appendleft(req)

    def _schedule_decode(self, decode_items: list[tuple[Request, int, int]]) -> bool:
        """Allocate growth blocks for running sequences; preempt LIFO if pool is full."""
        preempted = False
        i = 0
        while i < len(self.running):
            req = self.running[i]
            pos = req.n_cached
            assert pos == req.seq_len - 1, f"running req {req.id} out of sync: {pos} vs {req.seq_len - 1}"
            needed = self.cache.blocks_for(pos + 1) - len(req.block_table)
            if needed > 0:
                preempted_self = False
                while self.cache.num_free < needed:
                    if self.prefilling:
                        self._preempt(self.prefilling.pop())
                        preempted = True
                    elif len(self.running) > 1:
                        victim = self.running.pop()
                        self._preempt(victim)
                        preempted = True
                        if victim is req:
                            preempted_self = True
                            break
                    else:
                        raise RuntimeError("KV cache exhausted for single running sequence")
                if preempted_self:
                    break
                req.block_table.extend(self.cache.alloc_blocks(needed))
            decode_items.append((req, pos, 1))
            i += 1
        return preempted

    def _schedule_prefill(
        self,
        prefill_items: list[tuple[Request, int, int]],
        budget: int,
        allow_admit: bool,
    ) -> None:
        """Schedule chunks for active prefilling requests, then admit from waiting."""
        # 1. Continue in-flight prefill / recomputation requests (FIFO).
        i = 0
        while i < len(self.prefilling) and budget > 0:
            req = self.prefilling[i]
            remaining = req.seq_len - req.n_cached
            if remaining <= 0:
                i += 1
                continue
            n = min(remaining, budget)
            needed = self.cache.blocks_for(req.n_cached + n) - len(req.block_table)
            if needed > self.cache.num_free:
                max_tokens = (len(req.block_table) + self.cache.num_free) * self.cache.block_size - req.n_cached
                while max_tokens <= 0 and not self.running and len(self.prefilling) - 1 > i:
                    self._preempt(self.prefilling.pop())
                    allow_admit = False
                    max_tokens = (len(req.block_table) + self.cache.num_free) * self.cache.block_size - req.n_cached
                if max_tokens <= 0:
                    break
                n = min(n, max_tokens)
                needed = self.cache.blocks_for(req.n_cached + n) - len(req.block_table)
            if needed > 0:
                req.block_table.extend(self.cache.alloc_blocks(needed))
            prefill_items.append((req, req.n_cached, n))
            budget -= n
            i += 1

        # 2. Admit from waiting if capacity, mode, budget, and free blocks allow.
        can_admit = allow_admit and (self.mode != "static" or (not self.running and not self.prefilling))
        while can_admit and budget > 0 and len(self.running) + len(self.prefilling) < self.max_batch_size:
            with self.lock:
                if not self.waiting:
                    break
                head = self.waiting[0]
                n = min(head.seq_len, budget)
                needed = self.cache.blocks_for(n)
                if needed > self.cache.num_free:
                    if self.cache.num_free == 0:
                        break
                    if self.prefill_budget is None and (self.running or self.prefilling):
                        break
                    n = min(n, self.cache.num_free * self.cache.block_size)
                    needed = self.cache.blocks_for(n)
                req = self.waiting.popleft()
            req.block_table = self.cache.alloc_blocks(needed)
            if req.t_admit == 0.0:
                req.t_admit = time.perf_counter()
            req.n_cached = 0
            self.prefilling.append(req)
            prefill_items.append((req, 0, n))
            budget -= n

    def _forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        meta: AttentionMetadata,
        logits_indices: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, self.cache, meta, logits_indices=logits_indices)

    def _execute_step(
        self,
        decode_items: list[tuple[Request, int, int]],
        prefill_items: list[tuple[Request, int, int]],
    ) -> tuple[int, int]:
        """Pack decode + prefill chunks into one ragged 1D forward pass."""
        dev = self.model.device

        # Group q_len == 1 items first (vectorized paged decode attention),
        # then q_len > 1 items (ragged paged prefill attention).
        single_items: list[tuple[Request, int, int, bool]] = [
            (req, start, 1, False) for req, start, _ in decode_items
        ]
        multi_items: list[tuple[Request, int, int, bool]] = []
        for req, start, n in prefill_items:
            if n == 1:
                single_items.append((req, start, 1, True))
            else:
                multi_items.append((req, start, n, True))

        ids_list: list[int] = []
        pos_list: list[int] = []
        decode_meta_in: list[tuple[list[int], int]] = []
        prefill_meta_in: list[tuple[list[int], int, int]] = []
        sample_indices: list[int] = []
        sample_reqs: list[tuple[Request, bool]] = []

        for req, start, _, from_prefill in single_items:
            p_len = len(req.prompt_ids)
            tok_id = req.prompt_ids[start] if start < p_len else req.output_ids[start - p_len]
            idx = len(ids_list)
            ids_list.append(tok_id)
            pos_list.append(start)
            decode_meta_in.append((req.block_table, start))
            if start + 1 == req.seq_len:
                sample_indices.append(idx)
                sample_reqs.append((req, from_prefill))

        for req, start, n, from_prefill in multi_items:
            tokens = req.prompt_ids if not req.output_ids else (req.prompt_ids + req.output_ids)
            ids_list.extend(tokens[start : start + n])
            pos_list.extend(range(start, start + n))
            prefill_meta_in.append((req.block_table, start, n))
            if start + n == req.seq_len:
                sample_indices.append(len(ids_list) - 1)
                sample_reqs.append((req, from_prefill))

        meta = self.cache.build_metadata(decode_meta_in, prefill_meta_in)
        input_ids = torch.tensor(ids_list, dtype=torch.long, device=dev)
        positions = torch.tensor(pos_list, dtype=torch.long, device=dev)
        logits_indices = torch.tensor(sample_indices, dtype=torch.long, device=dev)

        logits = self._forward(input_ids, positions, meta, logits_indices)

        for req, start, n, _ in single_items:
            req.n_cached = start + n
        for req, start, n, _ in multi_items:
            req.n_cached = start + n

        admitted = 0
        if sample_reqs:
            toks = sample(logits, [r.sampling for r, _ in sample_reqs], self.gen).tolist()
            for (req, from_prefill), tok in zip(sample_reqs, toks):
                if from_prefill:
                    is_first_token = len(req.output_ids) == 0
                    self.prefilling.remove(req)
                    self.running.append(req)
                    if is_first_token:
                        admitted += 1
                self._append(req, tok)

        return len(sample_reqs), admitted

    def _drop_prefilling(self) -> None:
        """Release blocks and finish prefilling requests that have a finish_reason."""
        if not any(r.finished for r in self.prefilling):
            return
        keep = []
        for req in self.prefilling:
            if req.finished:
                self.cache.free_blocks(req.block_table)
                req.block_table.clear()
                self._finish(req)
            else:
                keep.append(req)
        self.prefilling = keep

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
                self.cache.free_blocks(req.block_table)
                req.block_table.clear()
                self._finish(req)
            else:
                still.append(req)
        self.running = still


def _validate(req: Request) -> None:
    if not req.prompt_ids:
        raise ValueError("prompt is empty: it must encode to at least one token")
    if req.max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")


def _expired(req: Request, now: float) -> bool:
    if req.cancel_requested:
        return True
    if req.deadline is not None and now > req.deadline:
        return True
    if req.t_admit == 0.0 and req.queue_deadline is not None and now > req.queue_deadline:
        return True
    return False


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
        x = torch.tensor(ids, dtype=torch.long, device=dev)
        pos = torch.arange(len(ids), dtype=torch.long, device=dev)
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
