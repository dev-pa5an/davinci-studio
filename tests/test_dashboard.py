"""Runs the real dashboard.py against a fake Streamlit (see streamlit_stub.py)."""
import asyncio
import os
import runpy
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from painter import jobs
import stubs
from streamlit_stub import FakeStreamlit, RerunSignal

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def st(monkeypatch, paintings_dir):
    fake = FakeStreamlit()
    monkeypatch.setitem(sys.modules, "streamlit", fake)
    monkeypatch.setenv("LEHMUS_API_KEY", "test-key")
    monkeypatch.setattr(time, "sleep", lambda s: None)      # the dashboard's poll delay
    return fake


def run_dashboard(st):
    """One script run, like Streamlit would do. Returns True if it ended in st.rerun()."""
    st.calls.clear()
    st.rerun_requested = False
    try:
        runpy.run_path(str(ROOT / "dashboard.py"), run_name="__main__")
    except RerunSignal:
        pass
    st.pressed = set()
    st.submit = False
    return st.rerun_requested


def click(st, key):
    """Simulate a click: run its on_click callback first (as Streamlit does), then re-run the script."""
    if key in st.callbacks:
        fn, args = st.callbacks[key]
        fn(*args)
    else:
        st.pressed = {key}
    return run_dashboard(st)


def write_drawing(d, n, score=None, satisfied=False, notes="", improvements=("fix x",)):
    import json
    d.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (200, 200), (n * 20 % 255, 100, 150)).save(d / f"drawing{n:03d}.png")
    if score is not None:
        crit = {"iteration": n, "score": score, "satisfied": satisfied, "summary": f"summary {n}",
                "strengths": [f"good {n}"], "improvements": list(improvements)}
        (d / f"drawing{n:03d}.json").write_text(json.dumps({"critique": crit, "painter_notes": notes}))


@pytest.fixture
def fake_run(monkeypatch):
    box = SimpleNamespace(gate=threading.Event(), fail=None, dir=None)

    async def run(subject, emit, should_stop):
        emit({"agent": "painter", "kind": "tool", "text": "draw_ellipse head"})
        while not box.gate.is_set():
            if should_stop():
                return {"stop_reason": "stopped"}
            await asyncio.sleep(0.005)
        if box.fail:
            raise box.fail
        write_drawing(box.dir, 1, score=9, satisfied=True)
        return {"approved": True, "iterations": 1, "final_score": 9}

    monkeypatch.setattr(jobs, "_default_run", run)
    return box


def finish(st, box):
    box.gate.set()
    st.cache_resource  # noqa: B018
    job = st._cache.get("get_job")
    if job:
        job.join(5)


# --------------------------------------------------------------------------- idle / gallery
def test_idle_with_no_drawings(st):
    assert run_dashboard(st) is False                      # no polling when nothing is running
    assert any("press **Draw**" in t for t in st.texts("info"))
    assert st.find("image") == [] and st.texts("caption")[0].startswith("Nothing drawn yet")
    (_, kw), = st.find("form_submit_button")
    assert kw["disabled"] is False


def test_latest_in_main_and_all_drawings_clickable_in_sidebar(st, paintings_dir):
    write_drawing(paintings_dir, 1, 4, notes="first try")
    write_drawing(paintings_dir, 2, 6)
    write_drawing(paintings_dir, 3, 7)
    run_dashboard(st)
    assert len(st.find("image", "sidebar")) == 3 and len(st.find("image", "col0")) == 1
    labels = [a[0] for a, k in st.find("button", "sidebar")]
    assert labels == ["Iteration 3 · 7/10 · latest", "Iteration 2 · 6/10", "Iteration 1 · 4/10"]
    assert "Iteration 3 · latest" in st.texts("subheader")
    (a, k), = st.find("metric")
    assert a == ("Critic score", "7/10")
    types = {k["key"]: k["type"] for a, k in st.find("button", "sidebar")}
    assert types["pick_drawing003.png"] == "primary" and types["pick_drawing001.png"] == "secondary"
    main_img = st.find("image", "col0")[0][0][0]
    assert main_img.size == (600, 600)                     # enlarged 3x for viewing
    assert st.find("download_button")[0][1]["file_name"] == "drawing003.png"


def test_clicking_a_previous_drawing_shows_it_and_latest_button_returns(st, paintings_dir):
    for n, score in ((1, 4), (2, 6), (3, 7)):
        write_drawing(paintings_dir, n, score, notes=f"note {n}")
    run_dashboard(st)
    click(st, "pick_drawing001.png")
    assert st.session_state["selected"] == "drawing001.png"
    assert "Iteration 1" in st.texts("subheader") and st.find("metric")[0][0] == ("Critic score", "4/10")
    assert "note 1" in st.texts("write")
    types = {k["key"]: k["type"] for a, k in st.find("button", "sidebar")}
    assert types["pick_drawing001.png"] == "primary" and types["pick_drawing003.png"] == "secondary"
    click(st, "pick_drawing003.png")                       # the latest one means "follow latest"
    assert st.session_state["selected"] is None and "Iteration 3 · latest" in st.texts("subheader")


def test_selection_of_a_vanished_drawing_falls_back_to_latest(st, paintings_dir):
    write_drawing(paintings_dir, 1, 5)
    st.session_state["selected"] = "drawing099.png"
    run_dashboard(st)
    assert "Iteration 1 · latest" in st.texts("subheader")


def test_improvements_are_hidden_once_approved(st, paintings_dir):
    write_drawing(paintings_dir, 1, 9, satisfied=True)
    run_dashboard(st)
    assert "Approved by the critic" in st.texts("success")
    assert not any("To improve" in t for t in st.texts("markdown"))


def test_unreadable_image_does_not_crash(st, paintings_dir):
    write_drawing(paintings_dir, 1, 5)
    (paintings_dir / "drawing002.png").write_bytes(b"half written")
    run_dashboard(st)
    assert any("could not be read" in t for t in st.texts("caption"))
    assert len(st.find("image", "sidebar")) == 1


# --------------------------------------------------------------------------- input validation
def test_empty_subject_is_rejected_without_starting_a_job(st):
    st.submit, st.text_input_value = True, "   "
    assert run_dashboard(st) is False
    assert "Type what you want drawn first." in st.texts("warning")
    assert st._cache["get_job"].snapshot()["state"] == jobs.IDLE


def test_missing_api_key_disables_draw(st, monkeypatch):
    monkeypatch.delenv("LEHMUS_API_KEY", raising=False)
    run_dashboard(st)
    assert any("LEHMUS_API_KEY" in t for t in st.texts("warning"))
    assert st.find("form_submit_button")[0][1]["disabled"] is True


# --------------------------------------------------------------------------- a full run
def test_draw_button_starts_agents_and_dashboard_follows_progress(st, paintings_dir, fake_run):
    fake_run.dir = paintings_dir
    st.submit, st.text_input_value = True, "a red barn"
    assert run_dashboard(st) is True                       # started -> st.rerun()
    assert st.session_state["selected"] is None

    assert run_dashboard(st) is True                       # running -> polls via st.rerun()
    (a, k), = st.find("progress")
    assert k["text"].startswith("“a red barn”") and "painter is drawing" in k["text"]
    assert st.find("form_submit_button")[0][1]["disabled"] is True      # cannot double-start
    assert st.find("text_area")[0][1]["disabled"] is True
    assert any("planning" in t for t in st.texts("info"))                # no drawing yet
    assert "stop_btn" in [k["key"] for a, k in st.find("button")]

    fake_run.gate.set()                                    # the agent "finishes round 1"
    st._cache["get_job"].join(5)
    assert run_dashboard(st) is False                      # done -> polling stops
    assert any("critic approved it after 1 round" in t for t in st.texts("success"))
    assert "Iteration 1 · latest" in st.texts("subheader")
    assert len(st.find("image", "sidebar")) == 1
    assert any("draw_ellipse head" in t for t in st.texts("code"))        # activity log


def test_progress_text_tracks_painter_and_critic_phases(st, paintings_dir, fake_run):
    fake_run.dir = paintings_dir
    st.submit, st.text_input_value = True, "a barn"
    run_dashboard(st)
    write_drawing(paintings_dir, 1)                         # painter saved drawing 1, critic not done yet
    run_dashboard(st)
    assert "the critic is reviewing drawing 1" in st.find("progress")[0][1]["text"]
    assert any("critic is reviewing this drawing" in t for t in st.texts("info"))
    write_drawing(paintings_dir, 1, score=5)                # critic done -> painter starts round 2
    run_dashboard(st)
    (a, k), = st.find("progress")
    assert "Round 2 of 10: the painter is drawing" in k["text"] and a[0] == pytest.approx(0.1)
    finish(st, fake_run)


def test_stale_files_from_a_previous_run_are_hidden_while_a_new_run_starts(st, paintings_dir, fake_run):
    write_drawing(paintings_dir, 1, 8)
    old = time.time() - 3600
    os.utime(paintings_dir / "drawing001.png", (old, old))
    run_dashboard(st)
    assert len(st.find("image", "sidebar")) == 1            # idle: the last run's drawing is shown
    fake_run.dir = paintings_dir
    st.submit, st.text_input_value = True, "a boat"
    run_dashboard(st)
    run_dashboard(st)
    assert st.find("image") == [] and st.texts("caption")[0].startswith("Nothing drawn yet")
    finish(st, fake_run)


def test_stop_button_stops_the_run(st, paintings_dir, fake_run):
    fake_run.dir = paintings_dir
    st.submit, st.text_input_value = True, "a boat"
    run_dashboard(st)
    run_dashboard(st)
    assert click(st, "stop_btn") is True
    st._cache["get_job"].join(5)
    assert st._cache["get_job"].snapshot()["state"] == jobs.STOPPED
    assert run_dashboard(st) is False
    assert any("Stopped" in t for t in st.texts("info"))


def test_a_failing_run_shows_the_error_and_allows_retry(st, paintings_dir, fake_run):
    fake_run.fail = RuntimeError("401 invalid api key")
    st.submit, st.text_input_value = True, "a boat"
    run_dashboard(st)
    fake_run.gate.set()
    st._cache["get_job"].join(5)
    assert run_dashboard(st) is False
    (msg,) = st.texts("error")
    assert "RuntimeError" in msg and "LEHMUS_API_KEY" in msg
    assert st.find("form_submit_button")[0][1]["disabled"] is False       # can try again


def test_run_that_finishes_without_a_drawing_says_so(st, paintings_dir, monkeypatch):
    async def nothing(subject, emit, should_stop):
        return {"approved": False}
    monkeypatch.setattr(jobs, "_default_run", nothing)
    st.submit, st.text_input_value = True, "a boat"
    run_dashboard(st)
    st._cache["get_job"].join(5)
    run_dashboard(st)
    assert any("produced no drawing" in t for t in st.texts("warning"))


def test_subject_box_accepts_long_descriptions(st):
    from painter import config
    run_dashboard(st)
    (_, kw), = st.find("text_area")
    assert kw["max_chars"] == config.MAX_SUBJECT_CHARS >= 1000 and kw["max_chars"] > 200
