"""Drives the callbacks + tools in the same order LoopAgent would, with a scripted painter and critic."""
import json

import pytest

from painter import callbacks as C, canvas, config, store
from painter import tools as T
import scripted_scene
from stubs import FakeCallbackContext, FakeLlmRequest, FakeTool, FakeToolContext


class Run:
    def __init__(self):
        self.state = {}
        self.cc = lambda: FakeCallbackContext(self.state)

    def tc(self):
        return FakeToolContext(self.state)


def painter_turn(run, steps_upto):
    C.painter_begin_turn(run.cc())
    req = FakeLlmRequest([])
    C.painter_show_canvas(run.cc(), req)                        # painter sees the canvas first
    tc = run.tc()
    scripted_scene.paint_scene(tc, upto=steps_upto)
    C.painter_save(run.cc())
    return req


def critic_turn(run, score, satisfied):
    C.critic_begin_turn(run.cc())
    req = FakeLlmRequest([])
    C.critic_show_painting(run.cc(), req)
    tc = run.tc()
    r = T.submit_critique(score, satisfied, "summary", ["roof"], [] if satisfied else ["fix roof"], tool_context=tc)
    C.critic_finish_turn(run.cc())
    return req, tc.actions.escalate


def run_loop(run, script):
    """script: list of (painter_steps, critic_score, critic_satisfied). Mimics LoopAgent semantics."""
    C.init_run_state(FakeCallbackContext(run.state, user_text="a barn"))
    for _ in range(config.MAX_ITERATIONS):
        if not script:
            break
        steps, score, sat = script.pop(0)
        painter_turn(run, steps)
        _, escalate = critic_turn(run, score, sat)
        if escalate:
            break
    C.finalize_run(run.cc())


def test_stops_early_when_critic_approves(paintings_dir):
    run = Run()
    run_loop(run, [(8, 4, False), (16, 6, False), (22, 9, True), (22, 9, True)])
    assert run.state[store.ITERATION] == 3 and run.state[store.STOP_REASON] == "approved"
    assert sorted(p.name for p in paintings_dir.glob("drawing*.png")) == [
        "drawing001.png", "drawing002.png", "drawing003.png"]
    summary = json.loads((paintings_dir / "run_summary.json").read_text())
    assert summary["final_painting"].endswith("drawing003.png") and summary["final_score"] == 9


def test_never_runs_more_than_ten_iterations(paintings_dir):
    run = Run()
    run_loop(run, [(22, 5, False)] * 25)
    assert run.state[store.ITERATION] == 10 and run.state[store.STOP_REASON] == "max_iterations"
    assert len(list(paintings_dir.glob("drawing*.png"))) == 10


def test_each_iteration_builds_on_the_previous_painting(paintings_dir):
    run = Run()
    C.init_run_state(FakeCallbackContext(run.state, user_text="a barn"))
    painter_turn(run, 8)
    critic_turn(run, 4, False)
    first = canvas.load_png(paintings_dir / "drawing001.png")
    # iteration 2: the painter SEES iteration 1's content before it draws anything
    C.painter_begin_turn(run.cc())
    req = FakeLlmRequest([])
    C.painter_show_canvas(run.cc(), req)
    shown = [p for p in req.contents[-1].parts if p.inline_data][0].inline_data.data
    assert shown == canvas.to_png_bytes(canvas.add_grid(first))
    assert run.state[store.LAYERS_CHECKPOINT] == run.state[store.LAYERS] and len(run.state[store.LAYERS]) == 7
    assert "fix roof" in run.state[store.CRITIC_FEEDBACK]       # critic feedback is in shared state


def test_guard_blocks_drawing_before_plan_then_allows_it():
    run = Run()
    C.init_run_state(FakeCallbackContext(run.state, user_text="a barn"))
    C.painter_begin_turn(run.cc())
    tc = run.tc()
    assert C.painter_guard_tool(FakeTool("draw_ellipse"), {}, tc)["status"] == "error"
    T.set_plan(list("abcde"), ["x=red"], list("xyz"), tool_context=tc)
    assert C.painter_guard_tool(FakeTool("draw_ellipse"), {}, tc) is None
