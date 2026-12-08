"""run_painting against a fake ADK (the real packages are not needed)."""
import asyncio
import sys
import types as pytypes
from types import SimpleNamespace

import pytest

from painter import runner, store


class FakeEvent:
    def __init__(self, author="painter", calls=(), responses=(), final=False, text=None, error=None):
        self.author, self._calls, self._resps, self._final = author, calls, responses, final
        self.content = SimpleNamespace(parts=[SimpleNamespace(text=text)]) if text else None
        self.error_message = error

    def get_function_calls(self):
        return [SimpleNamespace(name=n, args=a) for n, a in self._calls]

    def get_function_responses(self):
        return [SimpleNamespace(name=n, response=r) for n, r in self._resps]

    def is_final_response(self):
        return self._final


@pytest.fixture
def fake_adk(monkeypatch):
    """Install fake google.adk.runners / sessions whose event stream the test controls."""
    box = SimpleNamespace(events=[], state={}, closed=False, consumed=0)

    class Runner:
        def __init__(self, **kw):
            pass

        def run_async(self, **kw):
            async def gen():
                try:
                    for e in box.events:
                        box.consumed += 1
                        yield e
                finally:
                    box.closed = True
            return gen()

    class Sessions:
        async def create_session(self, **kw):
            return SimpleNamespace(id="s1")

        async def get_session(self, **kw):
            return SimpleNamespace(state=box.state)

    monkeypatch.setitem(sys.modules, "google.adk.runners", pytypes.ModuleType("google.adk.runners"))
    sys.modules["google.adk.runners"].Runner = Runner
    monkeypatch.setitem(sys.modules, "google.adk.sessions", pytypes.ModuleType("google.adk.sessions"))
    sys.modules["google.adk.sessions"].InMemorySessionService = Sessions
    return box


def run(subject="a barn", **kw):
    return asyncio.run(runner.run_painting(subject, **kw))


def test_events_become_progress_messages_and_result_comes_from_state(fake_adk):
    fake_adk.events = [
        FakeEvent(calls=[("set_plan", {"plan_steps": []}), ("draw_ellipse", {"label": "roof"})]),
        FakeEvent(responses=[("draw_ellipse", {"status": "error", "message": "bad colour"})]),
        FakeEvent(final=True, text="Drew a roof."),
        FakeEvent("critic", responses=[("submit_critique", {"score": 9, "approved": True, "note": ""})]),
    ]
    fake_adk.state = {store.ITERATION: 2, store.STOP_REASON: "approved", store.PAINTING_PATH: "p/drawing002.png",
                      store.CRITIQUE: {"satisfied": True, "score": 9}}
    got = []
    res = run(emit=got.append)
    assert [(e["agent"], e["kind"], e["text"]) for e in got] == [
        ("painter", "tool", "set_plan"), ("painter", "tool", "draw_ellipse roof"),
        ("painter", "error", "draw_ellipse: bad colour"), ("painter", "note", "Drew a roof."),
        ("critic", "critique", "score 9/10 - approved")]
    assert res["approved"] and res["iterations"] == 2 and res["final_score"] == 9
    assert res["stop_reason"] == "approved" and res["final_painting"].endswith("drawing002.png")
    assert fake_adk.closed


def test_model_errors_are_reported(fake_adk):
    fake_adk.events = [FakeEvent(error="rate limited")]
    got = []
    run(emit=got.append)
    assert got[0]["kind"] == "error" and "rate limited" in got[0]["text"]


def test_stop_ends_the_stream_early_and_closes_it(fake_adk):
    fake_adk.events = [FakeEvent(calls=[("draw_ellipse", {})]) for _ in range(10)]
    fake_adk.state = {store.ITERATION: 1, store.CRITIQUE: {"satisfied": True, "score": 9}}
    calls = {"n": 0}

    def should_stop():
        calls["n"] += 1
        return calls["n"] >= 3

    res = run(should_stop=should_stop)
    assert fake_adk.consumed == 3 and fake_adk.closed
    assert res["stop_reason"] == "stopped" and res["approved"] is False   # never "approved" after a stop


def test_defaults_work_without_callbacks_and_with_empty_state(fake_adk):
    fake_adk.events = [FakeEvent(calls=[("x", None)])]
    res = run()
    assert res["iterations"] == 0 and res["stop_reason"] == "max_iterations" and res["critique"] == {}
