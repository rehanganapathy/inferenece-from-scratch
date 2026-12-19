"""Server failure paths (phase 2, A1 to A5) on the tiny model. No download.

Most tests go through httpx's ASGI transport, which buffers each response
whole. The disconnect test needs a real socket, so it runs uvicorn in a thread.
"""

import asyncio
import contextlib
import json
import threading
import time

import httpx
import pytest

from engine import server
from engine.server import Engine, Settings
from tests.tiny import TINY, ByteTokenizer, tiny_model


def make_engine(**kw) -> Engine:
    kw.setdefault("max_batch", 4)
    kw.setdefault("max_len", 1024)
    return Engine(Settings(**kw), TINY, tiny_model(), ByteTokenizer())


@contextlib.contextmanager
def serve(**kw):
    """(loop, client, engine) around a running app with a tiny engine."""
    server.engine_factory = lambda: make_engine(**kw)

    async def run():
        async with server.lifespan(server.app):
            transport = httpx.ASGITransport(app=server.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t", timeout=30) as c:
                yield c, server.engine

    gen = run()
    loop = asyncio.new_event_loop()
    try:
        c, eng = loop.run_until_complete(gen.__anext__())
        yield loop, c, eng
    finally:
        with contextlib.suppress(StopAsyncIteration):
            loop.run_until_complete(gen.__anext__())
        loop.close()
        server.engine_factory = Engine.load


def events(body: str):
    return [json.loads(line[6:]) for line in body.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"]


def gen(c, **body):
    body.setdefault("max_tokens", 8)
    return c.post("/generate", json={"prompt": "hello", **body})


def wait_until(cond, timeout=5.0):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.01)
    return False


# --- A1 ----------------------------------------------------------------------


def test_bad_input_is_4xx_and_server_keeps_serving():
    with serve() as (loop, c, eng):
        async def go():
            return [
                (await gen(c, prompt="")).status_code,
                (await gen(c, temperature=-1)).status_code,
                (await gen(c, top_p=0)).status_code,
                (await gen(c, top_k=-3)).status_code,
                (await gen(c, max_tokens=0)).status_code,
                (await gen(c, max_tokens=5000)).status_code,
                (await c.post("/v1/chat/completions",
                              json={"messages": [{"role": "wizard", "content": "x"}]})).status_code,
                (await c.post("/v1/chat/completions", json={"messages": []})).status_code,
            ]
        codes = loop.run_until_complete(go())
        assert all(400 <= s < 500 for s in codes), codes
        assert codes[0] == 400   # empty prompt reaches our check, not pydantic's
        r = loop.run_until_complete(gen(c, max_tokens=6))
        assert r.status_code == 200 and events(r.text)[-1]["finish_reason"] == "length"
        assert eng.cache.num_free == eng.cache.num_blocks


def test_nan_temperature_rejected():
    with serve() as (loop, c, _):
        r = loop.run_until_complete(c.post("/generate", content=b'{"prompt":"x","temperature":NaN}',
                                           headers={"content-type": "application/json"}))
        assert 400 <= r.status_code < 500


# --- A2 ----------------------------------------------------------------------


def test_step_failure_ends_streams_with_error_then_recovers():
    with serve() as (loop, c, eng):
        orig = eng.sched._forward
        calls = {"n": 0}

        def boom_once(*args):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("injected forward failure")
            return orig(*args)

        eng.sched._forward = boom_once

        async def go():
            return await asyncio.gather(gen(c, max_tokens=20), gen(c, prompt="other", max_tokens=20))

        dones = [events(r.text)[-1] for r in loop.run_until_complete(go())]
        # Whoever was in the failing decode ends with an error; a request that
        # arrived after it runs normally.
        assert any(d["finish_reason"] == "error" and "injected" in d["error"] for d in dones)
        assert all(d["finish_reason"] in ("error", "length") for d in dones)
        assert eng.cache.num_free == eng.cache.num_blocks
        r = loop.run_until_complete(gen(c, max_tokens=6))
        assert events(r.text)[-1]["finish_reason"] == "length"
        assert loop.run_until_complete(c.get("/health")).status_code == 200


def test_repeated_step_failures_mark_unhealthy():
    with serve(max_step_failures=2) as (loop, c, eng):
        def boom(*args):
            raise RuntimeError("device lost")

        eng.sched._forward = boom
        for _ in range(2):
            r = loop.run_until_complete(gen(c, max_tokens=5))
            assert events(r.text)[-1]["finish_reason"] == "error"
        assert not eng.healthy
        h = loop.run_until_complete(c.get("/health"))
        assert h.status_code == 503 and "device lost" in h.json()["error"]
        assert loop.run_until_complete(gen(c)).status_code == 503


def test_chat_non_stream_error_is_500():
    with serve() as (loop, c, eng):
        def boom(*args):
            raise RuntimeError("bad step")

        eng.sched._forward = boom
        r = loop.run_until_complete(c.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "hi"}], "max_tokens": 5}))
        assert r.status_code == 500 and "bad step" in r.json()["error"]["message"]


# --- A3 ----------------------------------------------------------------------


def test_client_disconnect_frees_slot():
    import uvicorn

    server.engine_factory = lambda: make_engine(max_len=8192)
    cfg = uvicorn.Config(server.app, host="127.0.0.1", port=0, log_level="warning", lifespan="on")
    srv = uvicorn.Server(cfg)
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    try:
        assert wait_until(lambda: srv.started, 10)
        port = srv.servers[0].sockets[0].getsockname()[1]
        eng = server.engine
        with httpx.stream("POST", f"http://127.0.0.1:{port}/generate",
                          json={"prompt": "hello", "max_tokens": 8000}, timeout=10) as r:
            got = 0
            for line in r.iter_lines():
                if line.startswith("data: "):
                    got += 1
                if got >= 3:
                    break
            assert eng.cache.num_free < eng.cache.num_blocks
        # Connection closed with ~8000 tokens to go.
        assert wait_until(lambda: eng.sched.finish_counts["cancelled"] == 1, 5), dict(eng.sched.finish_counts)
        assert eng.cache.num_free == eng.cache.num_blocks
        assert eng.sched.n_tokens < 8000
    finally:
        srv.should_exit = True
        th.join(10)
        server.engine_factory = Engine.load


def test_stream_text_close_cancels_request():
    """The same path without sockets: closing the generator early cancels."""
    with serve() as (loop, _, eng):
        async def go():
            req, q = eng.submit([104, 105], 500, server.SamplingParams())
            agen = eng.stream_text(req, q)
            await agen.__anext__()
            await agen.aclose()
            for _ in range(200):
                if req.finished:
                    break
                await asyncio.sleep(0.01)
            return req

        req = loop.run_until_complete(go())
        assert req.finish_reason == "cancelled" and len(req.output_ids) < 500
        assert eng.cache.num_free == eng.cache.num_blocks


# --- A4 / A5 -----------------------------------------------------------------


def test_overload_sheds_with_429_and_admitted_requests_finish():
    with serve(max_batch=1, max_queue=2) as (loop, c, eng):
        orig = eng.sched._forward
        eng.sched._forward = lambda *a: (time.sleep(0.002), orig(*a))[1]

        async def go():
            return await asyncio.gather(*(gen(c, max_tokens=50) for _ in range(8)))

        rs = loop.run_until_complete(go())
        codes = [r.status_code for r in rs]
        assert codes.count(429) >= 4, codes
        assert all(r.headers.get("retry-after") == "1" for r in rs if r.status_code == 429)
        for r in rs:
            if r.status_code == 200:
                assert events(r.text)[-1]["finish_reason"] == "length"
        assert eng.sched.finished == []   # server mode keeps counters only
        st = loop.run_until_complete(c.get("/stats")).json()
        assert st["finish_reasons"] == {"length": codes.count(200)} and st["free_slots"] == 1


def test_queue_wait_timeout_reported_in_stream():
    with serve(max_batch=1, max_queue_wait_s=0.05) as (loop, c, eng):
        orig = eng.sched._forward
        eng.sched._forward = lambda *a: (time.sleep(0.002), orig(*a))[1]

        async def go():
            first = asyncio.create_task(gen(c, max_tokens=200))
            await asyncio.sleep(0.02)
            second = await gen(c, max_tokens=5)
            return await first, second

        first, second = loop.run_until_complete(go())
        assert events(first.text)[-1]["finish_reason"] == "length"
        done = events(second.text)[-1]
        assert done["finish_reason"] == "timeout" and done["usage"]["completion_tokens"] == 0


@pytest.mark.parametrize("stream", [True, False])
def test_chat_completions_tiny(stream):
    with serve() as (loop, c, _):
        r = loop.run_until_complete(c.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "hi"}], "max_tokens": 7, "stream": stream}))
        assert r.status_code == 200
        if stream:
            assert events(r.text)[-1]["choices"][0]["finish_reason"] == "length"
        else:
            assert r.json()["usage"]["completion_tokens"] == 7
