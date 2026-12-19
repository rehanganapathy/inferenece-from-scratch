"""Scheduler and paged KV cache on a tiny random-init model. No download, CPU, a few seconds.

The exact gates are repeated here because they hold for any weights; the real
checkpoint versions live in test_parity.py under the `weights` marker.
"""

import time

import pytest
import torch

from engine.cache import PagedKVCache
from engine.model import generate_cached, generate_naive
from engine.sched import NaiveScheduler, QueueFull, Request, Scheduler
from tests.tiny import TINY, ByteTokenizer, tiny_model

EOS = TINY.eos_token_ids


@pytest.fixture(scope="module")
def tm():
    return tiny_model()


@pytest.fixture
def tcache(tm):
    return PagedKVCache.for_slots(TINY, num_slots=4, max_len=256, device=tm.device, dtype=tm.dtype, block_size=16)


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
    assert tcache.num_free == tcache.num_blocks


@pytest.mark.parametrize("mode", ["continuous", "static"])
def test_batched_matches_single(tm, tcache, tprompts, mode):
    lens = [5, 20, 9, 16, 3, 12]
    oracle = [generate_cached(tm, tcache, ids, n, EOS) for ids, n in zip(tprompts, lens)]
    sched = Scheduler(tm, tcache, max_batch_size=3, mode=mode)
    reqs = [sched.add(Request(prompt_ids=ids, max_new_tokens=n)) for ids, n in zip(tprompts, lens)]
    drain(sched)
    assert [r.output_ids for r in reqs] == oracle
    assert max(s.running for s in sched.stats) > 1
    assert tcache.num_free == tcache.num_blocks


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


def test_rejects_request_exceeding_block_pool(tm):
    tiny_pool = PagedKVCache(TINY, num_blocks=2, block_size=8, device=tm.device, dtype=tm.dtype)
    sched = Scheduler(tm, tiny_pool, max_batch_size=2)
    with pytest.raises(ValueError):
        sched.add(Request(prompt_ids=[1] * 12, max_new_tokens=10))


# --- A2: failures stay contained ------------------------------------------------


def test_fail_running_frees_every_block(tm, tcache, tprompts):
    ended = []
    sched = Scheduler(tm, tcache, max_batch_size=4)
    for ids in tprompts[:3]:
        sched.add(Request(prompt_ids=ids, max_new_tokens=50, on_token=lambda r, t: t is None and ended.append(r)))
    sched.step()
    assert len(sched.running) == 3
    assert tcache.num_free < tcache.num_blocks
    assert sched.fail_running("step blew up") == 3
    assert tcache.num_free == tcache.num_blocks and not sched.running and not sched.prefilling
    assert [r.finish_reason for r in ended] == ["error"] * 3
    # The scheduler still works afterwards.
    r = sched.add(Request(prompt_ids=tprompts[0], max_new_tokens=5))
    drain(sched)
    assert r.output_ids == generate_cached(tm, tcache, tprompts[0], 5, EOS)


# --- A3: cancel -----------------------------------------------------------------


def test_cancel_running_frees_blocks_next_step_and_keeps_others_exact(tm, tcache, tprompts):
    sched = Scheduler(tm, tcache, max_batch_size=4)
    victim = sched.add(Request(prompt_ids=tprompts[0], max_new_tokens=100))
    keep = [sched.add(Request(prompt_ids=ids, max_new_tokens=20)) for ids in tprompts[1:3]]
    for _ in range(3):
        sched.step()
    n_before = len(victim.output_ids)
    used_before = tcache.num_used
    victim_blocks = len(victim.block_table)
    sched.cancel(victim)
    sched.step()
    assert victim.finish_reason == "cancelled" and not victim.block_table
    assert len(victim.output_ids) == n_before, "cancelled request decoded another token"
    assert tcache.num_used <= used_before - victim_blocks + len(keep)
    drain(sched)
    assert [r.output_ids for r in keep] == [generate_cached(tm, tcache, ids, 20, EOS) for ids in tprompts[1:3]]
    assert tcache.num_free == tcache.num_blocks


def test_cancel_waiting_never_admits(tm, tcache, tprompts):
    sched = Scheduler(tm, tcache, max_batch_size=1)
    first = sched.add(Request(prompt_ids=tprompts[0], max_new_tokens=5))
    queued = sched.add(Request(prompt_ids=tprompts[1], max_new_tokens=5))
    sched.step()
    sched.cancel(queued)
    drain(sched)
    assert queued.finish_reason == "cancelled" and queued.output_ids == [] and queued.t_admit == 0.0
    assert first.finish_reason == "length"
    assert tcache.num_free == tcache.num_blocks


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
    orig = sched._forward
    sched._forward = lambda *a: (time.sleep(0.002), orig(*a))[1]   # tiny model is too fast
    r = sched.add(Request(prompt_ids=tprompts[0], max_new_tokens=200, deadline=time.perf_counter() + 0.05))
    t0 = time.perf_counter()
    drain(sched)
    assert r.finish_reason == "timeout" and 0 < len(r.output_ids) < 200
    assert time.perf_counter() - t0 < 1.0
    assert tcache.num_free == tcache.num_blocks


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
    assert tcache.num_free == tcache.num_blocks


def test_tiny_model_is_deterministic():
    a, b = tiny_model(seed=3), tiny_model(seed=3)
    ids = torch.tensor([[1, 2, 3]])
    pos = torch.arange(3)[None]
    assert torch.equal(a(ids, pos), b(ids, pos))


# --- B1 + B2: unified ragged prefill/decode + paged KV attention ----------------


@pytest.mark.parametrize("budget", [1, 3, 7, 16, 64, None])
def test_chunked_prefill_matches_single(tm, tprompts, budget):
    """Every chunk size, with arrivals mid-flight so chunks, decode rows,
    and block allocations all interleave in unified forwards. Token for token."""
    cache = PagedKVCache.for_slots(TINY, num_slots=4, max_len=256, device=tm.device, dtype=tm.dtype, block_size=8)
    prompts = tprompts + [tprompts[4] * 3, tprompts[1] + tprompts[3]]
    lens = [5, 20, 9, 16, 3, 12, 7, 11]
    oracle = [generate_cached(tm, cache, ids, n, EOS) for ids, n in zip(prompts, lens)]
    sched = Scheduler(tm, cache, max_batch_size=4, prefill_budget=budget)
    reqs = []
    for i, (ids, n) in enumerate(zip(prompts, lens)):
        reqs.append(sched.add(Request(prompt_ids=ids, max_new_tokens=n)))
        if i % 3 == 2:
            for _ in range(4):
                sched.step()
    drain(sched)
    assert [r.output_ids for r in reqs] == oracle
    assert cache.num_free == cache.num_blocks and not sched.prefilling
    if budget is not None and budget <= 16:
        assert max(st.prefill_tokens for st in sched.stats) <= budget
        assert max(st.prefilling for st in sched.stats) > 0


def test_unified_single_forward_for_mixed_decode_and_chunked_prefill(tm, tprompts):
    """Decode tokens and prefill chunks run in ONE ragged 1D forward with zero padding,
    and lm_head skips intermediate prefill chunks."""
    cache = PagedKVCache.for_slots(TINY, num_slots=4, max_len=512, device=tm.device, dtype=tm.dtype, block_size=16)
    sched = Scheduler(tm, cache, max_batch_size=4, prefill_budget=8)
    runner = sched.add(Request(prompt_ids=tprompts[2], max_new_tokens=60))
    sched.step()
    sched.step()
    long_req = sched.add(Request(prompt_ids=list(range(200)), max_new_tokens=4))

    recorded: list[tuple[int, int, int, int]] = []  # (ndim, total_tokens, num_decode, num_logits)
    orig = sched._forward

    def spy(input_ids, positions, meta, logits_indices):
        recorded.append((input_ids.ndim, int(input_ids.numel()), meta.num_decode, int(logits_indices.numel())))
        return orig(input_ids, positions, meta, logits_indices)

    sched._forward = spy
    seen = []
    while long_req.n_prefilled < 200:
        before = len(runner.output_ids)
        calls_before = len(recorded)
        st = sched.step()
        assert len(recorded) == calls_before + 1, "mixed decode+prefill must be ONE forward pass"
        seen.append(st.prefill_tokens)
        assert len(runner.output_ids) == before + 1, "running stream skipped a step during prefill"

    # First 24 chunks: 1 decode token + 8 prefill tokens = 9 exact tokens (zero padding), only 1 logit computed!
    assert all(r == (1, 9, 1, 1) for r in recorded[:-1]), recorded[:-1]
    # Final chunk (25th): 1 decode + 8 prefill = 9 tokens, both emit => 2 logits!
    assert recorded[-1] == (1, 9, 1, 2)
    assert len(seen) == 25 and set(seen) == {8}
    drain(sched)
    assert long_req.output_ids == generate_cached(tm, cache, list(range(200)), 4, EOS)
    assert cache.num_free == cache.num_blocks


def test_whole_prompt_prefill_is_one_ragged_forward(tm, tcache, tprompts):
    """prefill_budget=None packs every admission's prompt into ONE 1D forward with zero padding."""
    sched = Scheduler(tm, tcache, max_batch_size=4)
    seen_shapes: list[tuple[int, int, int]] = []
    orig = sched._forward

    def spy(input_ids, positions, meta, logits_indices):
        seen_shapes.append((input_ids.ndim, int(input_ids.numel()), int(logits_indices.numel())))
        return orig(input_ids, positions, meta, logits_indices)

    sched._forward = spy
    for ids in tprompts[:4]:
        sched.add(Request(prompt_ids=ids, max_new_tokens=3))
    st = sched.step()
    expected_tokens = sum(map(len, tprompts[:4]))
    assert seen_shapes == [(1, expected_tokens, 4)]
    assert st.admitted == 4 and st.prefill_tokens == expected_tokens
    drain(sched)
    assert tcache.num_free == tcache.num_blocks


def test_cancel_while_prefilling_frees_blocks(tm, tprompts):
    cache = PagedKVCache.for_slots(TINY, num_slots=2, max_len=512, device=tm.device, dtype=tm.dtype, block_size=8)
    sched = Scheduler(tm, cache, max_batch_size=2, prefill_budget=4)
    r = sched.add(Request(prompt_ids=list(range(100)), max_new_tokens=4))
    sched.step()
    assert sched.prefilling == [r] and r.n_prefilled == 4 and len(r.block_table) == 1
    sched.cancel(r)
    sched.step()
    assert r.finish_reason == "cancelled" and r.output_ids == [] and cache.num_free == cache.num_blocks


def test_paged_pool_runs_more_short_requests_than_contiguous_slots(tm, tprompts):
    """With block_size=8 and 16 blocks (128 tokens total), a contiguous max_len=64
    pool could only fit 2 sequences. PagedKVCache runs 8 short sequences concurrently."""
    cache = PagedKVCache(TINY, num_blocks=16, block_size=8, device=tm.device, dtype=tm.dtype, max_seq_len=64)
    sched = Scheduler(tm, cache, max_batch_size=8)
    short_prompt = tprompts[2]   # len 1
    oracle = generate_cached(tm, cache, short_prompt, 10, EOS)
    reqs = [sched.add(Request(prompt_ids=short_prompt, max_new_tokens=10)) for _ in range(8)]
    drain(sched)
    assert max(st.running for st in sched.stats) == 8
    assert all(r.output_ids == oracle for r in reqs)
    assert cache.num_free == cache.num_blocks


@pytest.mark.parametrize("budget", [None, 1, 7, 16])
def test_paged_preemption_and_recomputation_matches_oracle(tm, tprompts, budget):
    """Tight block pool forces LIFO preemption mid-decode and recomputation on re-admission.
    Every sequence must still match the single-request oracle token for token."""
    # 6 blocks * 4 tokens = 24 tokens total. Each request needs up to ~16-20 tokens (4-5 blocks),
    # so 4 concurrent requests oversubscribe the pool and force multiple preemptions.
    cache = PagedKVCache(TINY, num_blocks=6, block_size=4, device=tm.device, dtype=tm.dtype, max_seq_len=24)
    prompts = [tprompts[0][:5], tprompts[1][:6], tprompts[2], tprompts[5]]
    lens = [14, 14, 16, 15]
    oracle = [generate_cached(tm, cache, ids, n, EOS) for ids, n in zip(prompts, lens)]

    sched = Scheduler(tm, cache, max_batch_size=4, prefill_budget=budget)
    reqs = [sched.add(Request(prompt_ids=ids, max_new_tokens=n)) for ids, n in zip(prompts, lens)]
    drain(sched)

    assert sched.n_preemptions > 0, "expected KV pressure to trigger at least one preemption"
    assert [r.output_ids for r in reqs] == oracle
    assert cache.num_free == cache.num_blocks


def test_prefill_deadlock_avoided_by_preempting_newer_prefill(tm):
    """Two chunked prefills fill the entire block pool with no running decode requests;
    the older prefill preempts the newer one instead of deadlocking."""
    cache = PagedKVCache(TINY, num_blocks=4, block_size=4, device=tm.device, dtype=tm.dtype, max_seq_len=16)
    p1 = list(range(12))
    p2 = list(range(10, 22))
    oracle = [generate_cached(tm, cache, p1, 3, EOS), generate_cached(tm, cache, p2, 3, EOS)]
    # Budget 16 allows both to take 2 blocks each on step 1 (8 tokens each), filling all 4 blocks.
    sched = Scheduler(tm, cache, max_batch_size=2, prefill_budget=16)
    r1 = sched.add(Request(prompt_ids=p1, max_new_tokens=3))
    r2 = sched.add(Request(prompt_ids=p2, max_new_tokens=3))
    drain(sched)
    assert [r1.output_ids, r2.output_ids] == oracle
    assert cache.num_free == cache.num_blocks
