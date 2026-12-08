import asyncio
import threading
import time

import pytest

from painter import jobs


def wait_for(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def quick_run(result=None, events=()):
    async def run(subject, emit, should_stop):
        for e in events:
            emit(e)
        return {"subject": subject, **(result or {"approved": True})}
    return run


def test_initial_state_is_idle():
    s = jobs.PaintingJob(quick_run()).snapshot()
    assert s["state"] == jobs.IDLE and s["log"] == [] and s["started_at"] is None and not s["stopping"]


def test_successful_run_records_result_and_log():
    job = jobs.PaintingJob(quick_run({"approved": True, "iterations": 3},
                                     [{"agent": "painter", "kind": "tool", "text": "draw_ellipse head"},
                                      {"agent": "critic", "kind": "critique", "text": "score 8/10"}]))
    assert job.start("  a   red barn ")
    job.join(5)
    s = job.snapshot()
    assert s["state"] == jobs.DONE and s["subject"] == "a red barn"           # whitespace normalised
    assert s["result"]["iterations"] == 3 and s["error"] is None
    assert [e["text"] for e in s["log"]] == ["draw_ellipse head", "score 8/10"] and s["last_agent"] == "critic"
    assert s["finished_at"] >= s["started_at"]


@pytest.mark.parametrize("subject", ["", "   ", None])
def test_empty_subject_is_refused(subject):
    job = jobs.PaintingJob(quick_run())
    assert job.start(subject) is False and job.snapshot()["state"] == jobs.IDLE


def test_long_subjects_are_kept_up_to_the_limit():
    assert jobs.MAX_SUBJECT >= 1000
    job = jobs.PaintingJob(quick_run())
    long = ("a detailed " * 80).strip()                  # ~880 chars, well past the old 200 limit
    job.start(long)
    job.join(5)
    assert job.snapshot()["subject"] == long
    job.start("x" * (jobs.MAX_SUBJECT + 500))
    job.join(5)
    assert len(job.snapshot()["subject"]) == jobs.MAX_SUBJECT


def test_second_start_is_refused_while_running_then_allowed_after():
    release = threading.Event()

    async def slow(subject, emit, should_stop):
        while not release.is_set():
            await asyncio.sleep(0.005)
        return {}

    job = jobs.PaintingJob(slow)
    assert job.start("first") is True
    assert job.snapshot()["state"] == jobs.RUNNING
    assert job.start("second") is False and job.snapshot()["subject"] == "first"
    release.set()
    job.join(5)
    assert job.snapshot()["state"] == jobs.DONE
    assert job.start("second") is True                 # a new run resets the old log/result
    job.join(5)
    assert job.snapshot()["subject"] == "second"


def test_stop_request_reaches_the_run_and_marks_it_stopped():
    seen = {}

    async def loops(subject, emit, should_stop):
        n = 0
        while not should_stop() and n < 1000:
            await asyncio.sleep(0.005)
            n += 1
        seen["n"] = n
        return {"stop_reason": "stopped"}

    job = jobs.PaintingJob(loops)
    job.start("x")
    assert wait_for(lambda: job.snapshot()["state"] == jobs.RUNNING)
    job.stop()
    assert job.snapshot()["stopping"] is True
    job.join(5)
    s = job.snapshot()
    assert s["state"] == jobs.STOPPED and seen["n"] < 1000 and s["stopping"] is False


def test_stop_flag_is_cleared_for_the_next_run():
    job = jobs.PaintingJob(quick_run())
    job.stop()                                        # stray stop while idle
    job.start("x")
    job.join(5)
    assert job.snapshot()["state"] == jobs.DONE


def test_crashing_run_becomes_an_error_state_not_a_dead_thread():
    async def boom(subject, emit, should_stop):
        raise RuntimeError("401 Unauthorized: invalid api key")

    job = jobs.PaintingJob(boom)
    job.start("x")
    job.join(5)
    s = job.snapshot()
    assert s["state"] == jobs.ERROR and "RuntimeError" in s["error"] and "LEHMUS_API_KEY" in s["error"]
    assert job.start("again") is True                 # can recover and run again
    job.join(5)


def test_network_errors_get_a_hint():
    assert "network" in jobs.friendly_error(ConnectionError("Connection refused")).lower()
    assert "LEHMUS_API_KEY" not in jobs.friendly_error(ValueError("bad value"))


def test_log_is_capped():
    ev = [{"agent": "painter", "kind": "tool", "text": str(i)} for i in range(jobs.MAX_LOG + 50)]
    job = jobs.PaintingJob(quick_run(events=ev))
    job.start("x")
    job.join(5)
    log = job.snapshot()["log"]
    assert len(log) == jobs.MAX_LOG and log[-1]["text"] == str(jobs.MAX_LOG + 49)


def test_snapshot_is_a_copy():
    job = jobs.PaintingJob(quick_run(events=[{"agent": "a", "kind": "k", "text": "t"}]))
    job.start("x")
    job.join(5)
    snap = job.snapshot()
    snap["log"].clear()
    snap["state"] = "hacked"
    assert len(job.snapshot()["log"]) == 1 and job.snapshot()["state"] == jobs.DONE
