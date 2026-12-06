"""Scheduler and cache on a tiny random-init model. No download, CPU, a few seconds.

The exact gates are repeated here because they hold for any weights; the real
checkpoint versions live in test_parity.py under the `weights` marker.
"""

import time

import pytest
import torch

from engine.cache import KVPool
from engine.model import generate_cached, generate_naive
from engine.sched import NaiveScheduler, QueueFull, Request, Scheduler
from tests.tiny import TINY, ByteTokenizer, tiny_model

EOS = TINY.eos_token_ids


@pytest.fixture(scope="module")
def tm():
    return tiny_model()


@pytest.fixture
def tcache(tm):
    return KVPool(TINY, num_slots=4, max_len=256, device=tm.device, dtype=tm.dtype)


@pytest.fixture(scope="module")
def tprompts():
    tok = ByteTokenizer()
    texts = ["hello world", "The quick brown fox", "a", "日本語のテキスト", "xyz" * 12, "q?"]
    return [tok.encode(t) for t in texts]


def drain(sched, limit=10_000):
    for _ in range(limit):
        if not sched.has_work():
            return
        sched.step()
    raise AssertionError("scheduler did not drain")


# --- exact gates ------------------------------------------------------------


def test_cached_matches_naive(tm, tcache, tprompts):
    for ids in tprompts[:3]:
        assert generate_cached(tm, tcache, ids, 32, EOS) == generate_naive(tm, ids, 32, EOS)


@pytest.mark.parametrize("mode", ["continuous", "static"])
def test_batched_matches_single(tm, tcache, tprompts, mode):
    lens = [5, 20, 9, 16, 3, 12]
    oracle = [generate_cached(tm, tcache, ids, n, EOS) for ids, n in zip(tprompts, lens)]
    sched = Scheduler(tm, tcache, max_batch_size=3, mode=mode)
    reqs = [sched.add(Request(prompt_ids=ids, max_new_tokens=n)) for ids, n in zip(tprompts, lens)]
    drain(sched)
    assert [r.output_ids for r in reqs] == oracle
    assert max(s.running for s in sched.stats) > 1
    assert tcache.num_free == tcache.num_slots


def test_naive_scheduler_matches_oracle(tm, tprompts):
    sched = NaiveScheduler(tm)
    reqs = [sched.add(Request(prompt_ids=ids, max_new_tokens=8)) for ids in tprompts[:2]]
    drain(sched)
    assert [r.output_ids for r in reqs] == [generate_naive(tm, ids, 8, EOS) for ids in tprompts[:2]]


# --- A1: input validation -----------------------------------------------------


@pytest.mark.parametrize("cls", ["Scheduler", "NaiveScheduler"])
def test_rejects_empty_prompt(tm, tcache, cls):
    sched = Scheduler(tm, tcache) if cls == "Scheduler" else NaiveScheduler(tm)
    with pytest.raises(ValueError, match="empty"):
        sched.add(Request(prompt_ids=[], max_new_tokens=4))
    assert not sched.has_work()


def test_rejects_zero_max_tokens_and_overlong(tm, tcache):
    sched = Scheduler(tm, tcache)
    with pytest.raises(ValueError):
        sched.add(Request(prompt_ids=[1], max_new_tokens=0))
    with pytest.raises(ValueError):
        sched.add(Request(prompt_ids=[1] * 200, max_new_tokens=100))


# --- A2: failures stay contained ------------------------------------------------


def test_prefill_failure_fails_only_that_request(tm, tcache, tprompts):
    sched = Scheduler(tm, tcache, max_batch_size=4)
    good = sched.add(Request(prompt_ids=tprompts[0], max_new_tokens=6))
    sched.step()   # `good` is now running
    bad = sched.add(Request(prompt_ids=tprompts[1], max_new_tokens=6))
    orig = sched._prefill_forward

    def flaky(rows):
        if any(r is bad for r, _, _ in rows):
            raise RuntimeError("boom")
        return orig(rows)

    sched._prefill_forward = flaky
    drain(sched)
    assert bad.finish_reason == "error" and "boom" in bad.error
    assert good.finish_reason == "length"
    assert good.output_ids == generate_cached(tm, tcache, tprompts[0], 6, EOS)
    assert tcache.num_free == tcache.num_slots


def test_fail_running_frees_every_slot(tm, tcache, tprompts):
    ended = []
    sched = Scheduler(tm, tcache, max_batch_size=4)
    for ids in tprompts[:3]:
        sched.add(Request(prompt_ids=ids, max_new_tokens=50, on_token=lambda r, t: t is None and ended.append(r)))
    sched.step()
    assert len(sched.running) == 3
    assert sched.fail_running("decode blew up") == 3
    assert tcache.num_free == tcache.num_slots and not sched.running
    assert [r.finish_reason for r in ended] == ["error"] * 3
    # The scheduler still works afterwards.
    r = sched.add(Request(prompt_ids=tprompts[0], max_new_tokens=5))
    drain(sched)
    assert r.output_ids == generate_cached(tm, tcache, tprompts[0], 5, EOS)


# --- A3: cancel -----------------------------------------------------------------


def test_cancel_running_frees_slot_next_step_and_keeps_others_exact(tm, tcache, tprompts):
    sched = Scheduler(tm, tcache, max_batch_size=4)
    victim = sched.add(Request(prompt_ids=tprompts[0], max_new_tokens=100))
    keep = [sched.add(Request(prompt_ids=ids, max_new_tokens=20)) for ids in tprompts[1:3]]
    for _ in range(3):
        sched.step()
    n_before = len(victim.output_ids)
    sched.cancel(victim)
    sched.step()
    assert victim.finish_reason == "cancelled" and victim.slot is None
    assert len(victim.output_ids) == n_before, "cancelled request decoded another token"
    assert tcache.num_free == tcache.num_slots - 2
    drain(sched)
    # Survivors were packed down past the cancelled slot and must be unaffected.
    assert [r.output_ids for r in keep] == [generate_cached(tm, tcache, ids, 20, EOS) for ids in tprompts[1:3]]


def test_cancel_waiting_never_admits(tm, tcache, tprompts):
    sched = Scheduler(tm, tcache, max_batch_size=1)
    first = sched.add(Request(prompt_ids=tprompts[0], max_new_tokens=5))
    queued = sched.add(Request(prompt_ids=tprompts[1], max_new_tokens=5))
    sched.step()
    sched.cancel(queued)
    drain(sched)
    assert queued.finish_reason == "cancelled" and queued.output_ids == [] and queued.t_admit == 0.0
    assert first.finish_reason == "length"


# --- A4: bounded history ----------------------------------------------------------


def test_server_mode_keeps_counters_not_history(tm, tcache, tprompts):
    sched = Scheduler(tm, tcache, max_batch_size=4, keep_history=False, history_size=8)
    for i in range(20):
        sched.add(Request(prompt_ids=tprompts[i % 6], max_new_tokens=3))
    drain(sched)
    assert sched.finished == [] and len(sched.stats) == 8
    assert sched.n_finished == 20 and sched.finish_counts["length"] == 20
    assert sched.n_tokens == 60 and sched.n_steps > 8


# --- A5: backpressure and deadlines -----------------------------------------------


def test_queue_full_raises(tm, tcache, tprompts):
    sched = Scheduler(tm, tcache, max_batch_size=1, max_waiting=2)
    sched.add(Request(prompt_ids=tprompts[0], max_new_tokens=5))
    sched.add(Request(prompt_ids=tprompts[1], max_new_tokens=5))
    with pytest.raises(QueueFull):
        sched.add(Request(prompt_ids=tprompts[2], max_new_tokens=5))
    sched.step()   # one admitted, one waiting: room again
    sched.add(Request(prompt_ids=tprompts[2], max_new_tokens=5))


def test_queue_deadline_times_out_waiting_request(tm, tcache, tprompts):
    sched = Scheduler(tm, tcache, max_batch_size=1)
    sched.add(Request(prompt_ids=tprompts[0], max_new_tokens=10))
    late = sched.add(Request(prompt_ids=tprompts[1], max_new_tokens=5,
                             queue_deadline=time.perf_counter() + 0.01))
    sched.step()
    time.sleep(0.02)
    sched.step()
    assert late.finish_reason == "timeout" and late.output_ids == []
    drain(sched)


def test_request_deadline_stops_running_request(tm, tcache, tprompts):
    sched = Scheduler(tm, tcache, max_batch_size=2)
    orig = sched._decode
    sched._decode = lambda batch: (time.sleep(0.002), orig(batch))[1]   # tiny model is too fast
    r = sched.add(Request(prompt_ids=tprompts[0], max_new_tokens=200, deadline=time.perf_counter() + 0.05))
    t0 = time.perf_counter()
    drain(sched)
    assert r.finish_reason == "timeout" and 0 < len(r.output_ids) < 200
    assert time.perf_counter() - t0 < 1.0
    assert tcache.num_free == tcache.num_slots


def test_every_request_ends_with_exactly_one_none(tm, tcache, tprompts):
    """Whatever the ending, each stream sees exactly one terminal None."""
    nones: dict[int, int] = {}

    def on_token(r, t):
        if t is None:
            nones[r.id] = nones.get(r.id, 0) + 1

    sched = Scheduler(tm, tcache, max_batch_size=2)
    rs = [sched.add(Request(prompt_ids=tprompts[i], max_new_tokens=8, on_token=on_token)) for i in range(5)]
    rs[4].queue_deadline = time.perf_counter() - 1      # already expired
    sched.step()
    sched.cancel(rs[0])
    sched.cancel(rs[3])
    drain(sched)
    assert nones == {r.id: 1 for r in rs}
    assert sorted(r.finish_reason for r in rs) == ["cancelled", "cancelled", "length", "length", "timeout"]
    assert tcache.num_free == tcache.num_slots


def test_tiny_model_is_deterministic():
    a, b = tiny_model(seed=3), tiny_model(seed=3)
    ids = torch.tensor([[1, 2, 3]])
    pos = torch.arange(3)[None]
    assert torch.equal(a(ids, pos), b(ids, pos))


# --- B1: chunked and batched prefill -------------------------------------------


def _count_calls(obj, name, log):
    orig = getattr(obj, name)

    def wrapped(*a):
        log.append(name)
        return orig(*a)

    setattr(obj, name, wrapped)


@pytest.mark.parametrize("budget", [1, 3, 7, 16, 64, None])
def test_chunked_prefill_matches_single(tm, tprompts, budget):
    """Every chunk size, with arrivals mid-flight so chunks, decode rows,
    retirements and promotions all interleave. Token for token."""
    cache = KVPool(TINY, num_slots=4, max_len=256, device=tm.device, dtype=tm.dtype)
    prompts = tprompts + [tprompts[4] * 3, tprompts[1] + tprompts[3]]
    lens = [5, 20, 9, 16, 3, 12, 7, 11]
    oracle = [generate_cached(tm, cache, ids, n, EOS) for ids, n in zip(prompts, lens)]
    calls: list[str] = []
    _count_calls(cache, "move", calls)
    _count_calls(cache, "swap", calls)
    sched = Scheduler(tm, cache, max_batch_size=4, prefill_budget=budget)
    reqs = []
    for i, (ids, n) in enumerate(zip(prompts, lens)):
        reqs.append(sched.add(Request(prompt_ids=ids, max_new_tokens=n)))
        if i % 3 == 2:
            for _ in range(4):
                sched.step()
    drain(sched)
    assert [r.output_ids for r in reqs] == oracle
    assert cache.num_free == cache.num_slots and not sched.prefilling
    if budget is not None and budget <= 16:
        assert max(st.prefill_tokens for st in sched.stats) <= budget
        assert max(st.prefilling for st in sched.stats) > 0
    if budget == 3:
        assert "swap" in calls, "promotion never had to swap; the test lost coverage"


def test_long_prompt_does_not_stall_running_stream(tm, tprompts):
    cache = KVPool(TINY, num_slots=4, max_len=512, device=tm.device, dtype=tm.dtype)
    sched = Scheduler(tm, cache, max_batch_size=4, prefill_budget=8)
    runner = sched.add(Request(prompt_ids=tprompts[2], max_new_tokens=60))
    sched.step()
    sched.step()
    long_req = sched.add(Request(prompt_ids=list(range(200)), max_new_tokens=4))
    seen = []
    while long_req.n_prefilled < 200:
        before = len(runner.output_ids)
        st = sched.step()
        seen.append(st.prefill_tokens)
        assert len(runner.output_ids) == before + 1, "running stream skipped a step during prefill"
    assert len(seen) == 25 and set(seen) == {8}
    drain(sched)
    assert long_req.output_ids == generate_cached(tm, cache, list(range(200)), 4, EOS)


def test_whole_prompt_prefill_is_one_forward(tm, tcache, tprompts):
    """prefill_budget=None batches every admission's prompt into one forward."""
    sched = Scheduler(tm, tcache, max_batch_size=4)
    forwards = []
    orig = sched._prefill_forward
    sched._prefill_forward = lambda rows: (forwards.append(len(rows)), orig(rows))[1]
    for ids in tprompts[:4]:
        sched.add(Request(prompt_ids=ids, max_new_tokens=3))
    st = sched.step()
    assert forwards == [4] and st.admitted == 4 and st.prefill_tokens == sum(map(len, tprompts[:4]))
    drain(sched)


def test_cancel_while_prefilling_frees_slot(tm, tprompts):
    cache = KVPool(TINY, num_slots=2, max_len=512, device=tm.device, dtype=tm.dtype)
    sched = Scheduler(tm, cache, max_batch_size=2, prefill_budget=4)
    r = sched.add(Request(prompt_ids=list(range(100)), max_new_tokens=4))
    sched.step()
    assert sched.prefilling == [r] and r.n_prefilled == 4
    sched.cancel(r)
    sched.step()
    assert r.finish_reason == "cancelled" and r.output_ids == [] and cache.num_free == 2
