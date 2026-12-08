import json

import pytest
from google.genai import types

from painter import callbacks as C, canvas, config, prompts, store
from painter import tools as T
import scripted_scene
import stubs
from stubs import FakeCallbackContext, FakeLlmRequest, FakeTool, FakeToolContext


def png_parts(content):
    return [p for p in content.parts if getattr(p, "inline_data", None)]


# ------------------------------ loop-level ------------------------------ #
def test_init_run_state_takes_subject_from_user_message_and_resets(paintings_dir):
    cc = FakeCallbackContext({store.LAYERS: [{"label": "old"}], store.ITERATION: 7}, user_text="  a quiet harbour ")
    assert C.init_run_state(cc) is None          # must not return content: that would end the invocation
    s = cc.state
    assert s[store.SUBJECT] == "a quiet harbour" and s[store.ITERATION] == 0 and s[store.LAYERS] == []
    assert s[store.HISTORY] == [] and s[store.STOP_REASON] == ""


def test_init_run_state_defaults_subject(paintings_dir):
    cc = FakeCallbackContext(user_text="")
    C.init_run_state(cc)
    assert cc.state[store.SUBJECT] == config.DEFAULT_SUBJECT
    cc2 = FakeCallbackContext({store.SUBJECT: "a lighthouse"})
    C.init_run_state(cc2)
    assert cc2.state[store.SUBJECT] == "a lighthouse"


def test_init_run_state_archives_previous_run(paintings_dir):
    paintings_dir.mkdir()
    (paintings_dir / "drawing001.png").write_bytes(b"x")
    (paintings_dir / "drawing002.png").write_bytes(b"x")
    (paintings_dir / "run_summary.json").write_text("{}")
    C.init_run_state(FakeCallbackContext(user_text="a barn"))
    assert not list(paintings_dir.glob("drawing*.png")) and not (paintings_dir / "run_summary.json").exists()
    (archive,) = list((paintings_dir / "archive").iterdir())
    assert sorted(p.name for p in archive.iterdir()) == ["drawing001.png", "drawing002.png", "run_summary.json"]


# -------------------------------- painter -------------------------------- #
def test_painter_begin_turn_counts_iterations_and_checkpoints():
    layers = [{"label": "a", "desc": "", "ops": []}]
    cc = FakeCallbackContext({store.LAYERS: layers, store.TOOL_CALLS: 40, store.TURN_ERRORS: 3,
                              store.CRITIC_FEEDBACK: "Score: 5/10"})
    assert C.painter_begin_turn(cc) is None
    assert cc.state[store.ITERATION] == 1 and cc.state[store.LAYERS_CHECKPOINT] == layers
    assert cc.state[store.TOOL_CALLS] == 0 and cc.state[store.TURN_ERRORS] == 0
    assert cc.state[store.PREVIOUS_CRITIQUE] == "Score: 5/10"
    C.painter_begin_turn(cc)
    assert cc.state[store.ITERATION] == 2


def test_guard_enforces_plan_first_and_budget(monkeypatch):
    tc = FakeToolContext()
    blocked = C.painter_guard_tool(FakeTool("draw_ellipse"), {}, tc)
    assert blocked["status"] == "error" and "set_plan" in blocked["message"]
    assert C.painter_guard_tool(FakeTool("set_plan"), {}, tc) is None
    tc.state[store.PLAN] = ["a"]
    assert C.painter_guard_tool(FakeTool("draw_ellipse"), {}, tc) is None
    monkeypatch.setattr(config, "MAX_TOOL_CALLS_PER_TURN", 3)
    tc.state[store.TOOL_CALLS] = 3
    over = C.painter_guard_tool(FakeTool("draw_curve"), {}, tc)
    assert over["status"] == "error" and "budget" in over["message"]


def test_track_tool_counts_errors_and_adds_hint(monkeypatch):
    monkeypatch.setattr(config, "MAX_ERRORS_PER_TURN", 2)
    tc = FakeToolContext()
    assert C.painter_track_tool(FakeTool("t"), {}, tc, {"status": "ok"}) is None
    assert C.painter_track_tool(FakeTool("t"), {}, tc, {"status": "error", "message": "m"}) is None
    out = C.painter_track_tool(FakeTool("t"), {}, tc, {"status": "error", "message": "m"})
    assert out["message"] == "m" and "hint" in out
    assert C.painter_track_tool(FakeTool("t"), {}, tc, "not a dict") is None


def test_painter_show_canvas_appends_image_without_mutating_history():
    cc = FakeCallbackContext({store.ITERATION: 2})
    original = types.Content(role="user", parts=[types.Part(text="hello")])
    req = FakeLlmRequest([original])
    assert C.painter_show_canvas(cc, req) is None
    assert original.parts[0].text == "hello" and len(original.parts) == 1   # shared object untouched
    (content,) = req.contents
    assert len(png_parts(content)) == 1 and content.parts[0].text == "hello"
    assert "Iteration 2" in content.parts[1].text and "blank" in content.parts[1].text


def test_painter_show_canvas_does_not_glue_onto_function_responses():
    fr = types.Content(role="user", parts=[types.Part(function_response={"name": "draw_ellipse"})])
    req = FakeLlmRequest([fr])
    C.painter_show_canvas(FakeCallbackContext({store.ITERATION: 1}), req)
    assert len(req.contents) == 2 and len(fr.parts) == 1 and png_parts(req.contents[1])
    empty = FakeLlmRequest([])
    C.painter_show_canvas(FakeCallbackContext({}), empty)
    assert len(empty.contents) == 1 and png_parts(empty.contents[0])


def test_painter_show_canvas_survives_render_failure(monkeypatch):
    monkeypatch.setattr(canvas, "render_layers", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    req = FakeLlmRequest([])
    assert C.painter_show_canvas(FakeCallbackContext({}), req) is None
    assert not png_parts(req.contents[0]) and "could not be rendered" in req.contents[0].parts[0].text


def test_painter_save_writes_numbered_png_and_history(paintings_dir):
    tc = FakeToolContext()
    scripted_scene.paint_scene(tc, upto=8)
    cc = FakeCallbackContext(tc.state)
    cc.state[store.ITERATION] = 1
    cc.state[store.PAINTER_NOTES] = "drew a body"
    assert C.painter_save(cc) is None
    p = paintings_dir / "drawing001.png"
    assert p.is_file() and canvas.load_png(p).size == (200, 200)
    assert cc.state[store.PAINTING_PATH] == str(p)
    assert cc.state[store.HISTORY][0]["layers"] == 7 and not cc.state[store.HISTORY][0]["rolled_back"]
    cc.state[store.ITERATION] = 2
    C.painter_save(cc)
    assert (paintings_dir / "drawing002.png").is_file() and len(cc.state[store.HISTORY]) == 2
    assert sorted(f.suffix for f in paintings_dir.iterdir()) == [".json", ".json", ".png", ".png"]  # no temp files
    side = json.loads((paintings_dir / "drawing001.json").read_text())
    assert side["iteration"] == 1 and side["painter_notes"] == "drew a body" and side["layers"] == 7


def test_painter_save_rolls_back_to_checkpoint_when_rendering_fails(paintings_dir, monkeypatch):
    good = [{"label": "a", "desc": "", "ops": []}]
    bad = good + [{"label": "bad", "desc": "", "ops": [{"t": "explode"}]}]
    cc = FakeCallbackContext({store.ITERATION: 3, store.LAYERS: bad, store.LAYERS_CHECKPOINT: good})
    C.painter_save(cc)
    assert cc.state[store.LAYERS] == good
    assert cc.state[store.HISTORY][0]["rolled_back"] is True
    assert (paintings_dir / "drawing003.png").is_file()


def test_painter_save_reports_failure_when_even_rollback_fails(paintings_dir):
    bad = [{"label": "bad", "desc": "", "ops": [{"t": "explode"}]}]
    cc = FakeCallbackContext({store.ITERATION: 1, store.LAYERS: bad, store.LAYERS_CHECKPOINT: bad})
    assert C.painter_save(cc) is None
    assert cc.state[store.PAINTING_PATH] == "" and not list(paintings_dir.glob("*.png"))


# --------------------------------- critic --------------------------------- #
def test_critic_begin_turn_never_returns_content():
    cc = FakeCallbackContext({store.CRITIC_TEXT: "stale", store.PAINTING_PATH: "/nope.png"})
    assert C.critic_begin_turn(cc) is None and cc.state[store.CRITIC_TEXT] == ""


def test_critic_sees_the_saved_file_with_rulers(paintings_dir):
    cc = FakeCallbackContext({store.ITERATION: 1})
    C.painter_save(cc)
    req = FakeLlmRequest([types.Content(role="user", parts=[types.Part(text="ctx")])])
    assert C.critic_show_painting(cc, req) is None
    (content,) = req.contents
    (img_part,) = png_parts(content)
    assert "drawing001.png" in content.parts[1].text
    saved = canvas.add_rulers(canvas.load_png(paintings_dir / "drawing001.png"))
    assert img_part.inline_data.data == canvas.to_png_bytes(saved)   # exactly the saved file + rulers


def test_critic_falls_back_to_rerender_when_file_missing(paintings_dir):
    cc = FakeCallbackContext({store.ITERATION: 1, store.PAINTING_PATH: str(paintings_dir / "gone.png")})
    req = FakeLlmRequest([])
    C.critic_show_painting(cc, req)
    assert png_parts(req.contents[0]) and "re-rendered" in req.contents[0].parts[0].text


def test_critic_finish_turn_provides_fallback_feedback(paintings_dir):
    cc = FakeCallbackContext({store.ITERATION: 2, store.CRITIC_TEXT: "The ears are too small."})
    C.critic_finish_turn(cc)
    c = cc.state[store.CRITIQUE]
    assert c["iteration"] == 2 and not c["satisfied"] and "ears are too small" in cc.state[store.CRITIC_FEEDBACK]
    # a real critique for this iteration is left alone
    real = {"iteration": 2, "score": 9, "satisfied": True, "summary": "ok", "strengths": [], "improvements": []}
    cc2 = FakeCallbackContext({store.ITERATION: 2, store.CRITIQUE: real})
    C.critic_finish_turn(cc2)
    assert cc2.state[store.CRITIQUE] is real


# --------------------------------- finalize ------------------------------- #
@pytest.mark.parametrize("satisfied,reason", [(True, "approved"), (False, "max_iterations")])
def test_finalize_run_writes_summary(paintings_dir, satisfied, reason):
    paintings_dir.mkdir()
    cc = FakeCallbackContext({store.SUBJECT: "a barn", store.ITERATION: 4, store.PAINTING_PATH: "p.png",
                              store.CRITIQUE: {"satisfied": satisfied, "score": 8}, store.HISTORY: [{"i": 1}]})
    assert C.finalize_run(cc) is None
    data = json.loads((paintings_dir / "run_summary.json").read_text())
    assert data["stop_reason"] == reason == cc.state[store.STOP_REASON]
    assert data["iterations"] == 4 and data["final_score"] == 8 and data["history"] == [{"i": 1}]


# --------------------------------- prompts -------------------------------- #
class Ctx:
    def __init__(self, state):
        self.state = state


def test_painter_prompt_first_vs_improvement():
    first = prompts.painter_instruction(Ctx({store.SUBJECT: "a barn", store.ITERATION: 1}))
    assert "NO PLAN YET" in first and "set_plan" in first and "ITERATION: 1 of 10" in first
    s = {store.SUBJECT: "a barn", store.ITERATION: 2, store.PLAN: ["head"], store.PALETTE: ["wall=#fff"],
         store.CRITIC_FEEDBACK: "Score: 5/10\n  1. {braces} stay literal",
         store.LAYERS: [{"label": "head", "desc": "ellipse c=(400,300)", "ops": []}]}
    later = prompts.painter_instruction(Ctx(s))
    assert "IMPROVEMENT ITERATION" in later and "{braces} stay literal" in later
    assert "head: ellipse c=(400,300)" in later and "wall=#fff" in later


def test_critic_prompt_mentions_notes_layers_and_last_iteration():
    s = {store.SUBJECT: "a barn", store.ITERATION: 10, store.PAINTER_NOTES: "I drew windows",
         store.LAYERS: [{"label": "left_window", "desc": "rect", "ops": []}],
         store.PREVIOUS_CRITIQUE: "Score: 5/10"}
    text = prompts.critic_instruction(Ctx(s))
    assert "I drew windows" in text and "left_window" in text and "LAST iteration" in text
    assert "previous critique" in text and "submit_critique" in text
    assert "LAST iteration" not in prompts.critic_instruction(Ctx({store.ITERATION: 2}))


# ------------------------------ sidecars (dashboard data) ------------------------------ #
def test_critic_writes_critique_into_the_sidecar_next_to_the_png(paintings_dir):
    cc = FakeCallbackContext({store.ITERATION: 1, store.PAINTER_NOTES: "note"})
    C.painter_save(cc)
    crit = {"iteration": 1, "score": 7, "satisfied": False, "summary": "good", "strengths": ["a"],
            "improvements": ["b"]}
    cc.state[store.CRITIQUE] = crit
    C.critic_finish_turn(cc)
    side = json.loads((paintings_dir / "drawing001.json").read_text())
    assert side["critique"] == crit and side["painter_notes"] == "note"     # merged, not overwritten
    assert not list(paintings_dir.glob("*.tmp"))


def test_no_sidecar_is_written_without_a_png(paintings_dir):
    cc = FakeCallbackContext({store.ITERATION: 4, store.CRITIC_TEXT: "x"})
    C.critic_finish_turn(cc)
    assert not paintings_dir.exists() or not list(paintings_dir.iterdir())


def test_init_run_state_archives_sidecars_too(paintings_dir):
    paintings_dir.mkdir()
    for n in ("drawing001.png", "drawing001.json"):
        (paintings_dir / n).write_text("x")
    C.init_run_state(FakeCallbackContext(user_text="a barn"))
    assert not list(paintings_dir.glob("drawing*"))
    (archive,) = list((paintings_dir / "archive").iterdir())
    assert sorted(p.name for p in archive.iterdir()) == ["drawing001.json", "drawing001.png"]
