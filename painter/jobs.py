"""Background job manager: runs one painting loop on a worker thread and exposes a snapshot.

The Streamlit dashboard re-executes its script on every interaction, so the agents must not run inside the
script. A single PaintingJob lives for the whole server process; the script starts/stops it and polls
snapshot(). Nothing here imports Streamlit or ADK (the default run function imports the runner lazily).
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Awaitable, Callable, Optional

from . import config

logger = logging.getLogger("ai_painter.jobs")

IDLE, RUNNING, DONE, STOPPED, ERROR = "idle", "running", "done", "stopped", "error"
MAX_LOG = 300
MAX_SUBJECT = config.MAX_SUBJECT_CHARS

RunFn = Callable[..., Awaitable[Optional[dict]]]


async def _default_run(subject, emit, should_stop):
    from .runner import run_painting
    return await run_painting(subject, emit=emit, should_stop=should_stop)


def friendly_error(exc: BaseException) -> str:
    """One readable line, with a hint for the failures people actually hit."""
    text = f"{type(exc).__name__}: {exc}".strip()
    low = text.lower()
    if any(k in low for k in ("api key", "api_key", "authentication", "unauthorized", "401", "invalid x-api-key")):
        text += "  (Check LEHMUS_API_KEY in your .env file.)"
    elif any(k in low for k in ("connection", "timed out", "timeout", "name or service", "unreachable")):
        text += "  (Could not reach the model server - check your network / VPN and the API base URL.)"
    return text[:800]


class PaintingJob:
    def __init__(self, run_fn: Optional[RunFn] = None):
        self._run_fn = run_fn or _default_run
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._s = self._fresh()

    @staticmethod
    def _fresh() -> dict:
        return {"state": IDLE, "subject": "", "started_at": None, "finished_at": None,
                "log": [], "last_agent": "", "result": None, "error": None}

    # ------------------------------------------------------------------ control
    def start(self, subject: str) -> bool:
        """Start a run. Returns False (and does nothing) if one is already running or subject is empty."""
        subject = " ".join((subject or "").split())[:MAX_SUBJECT]
        if not subject:
            return False
        with self._lock:
            if self._s["state"] == RUNNING:
                return False
            self._stop.clear()
            self._s = self._fresh()
            self._s.update(state=RUNNING, subject=subject, started_at=time.time())
            self._thread = threading.Thread(target=self._worker, args=(subject,), name="painting-job",
                                            daemon=True)
            self._thread.start()
        return True

    def stop(self) -> None:
        """Ask the run to stop; it ends after the current model/tool step."""
        self._stop.set()

    def snapshot(self) -> dict:
        """A copy that is safe to read from any thread."""
        with self._lock:
            s = dict(self._s)
            s["log"] = list(self._s["log"])
            s["stopping"] = self._stop.is_set() and s["state"] == RUNNING
            return s

    def join(self, timeout: Optional[float] = None) -> None:
        t = self._thread
        if t is not None:
            t.join(timeout)

    # ------------------------------------------------------------------ worker
    def _emit(self, event: dict) -> None:
        with self._lock:
            log = self._s["log"]
            log.append({"t": time.time(), "agent": event.get("agent", ""), "kind": event.get("kind", ""),
                        "text": str(event.get("text", ""))[:400]})
            del log[:-MAX_LOG]
            if event.get("agent"):
                self._s["last_agent"] = event["agent"]

    def _worker(self, subject: str) -> None:
        result, error = None, None
        try:
            result = asyncio.run(self._run_fn(subject, emit=self._emit, should_stop=self._stop.is_set))
        except BaseException as exc:  # noqa: BLE001 - the thread must never die silently
            logger.exception("painting run failed")
            error = friendly_error(exc)
        with self._lock:
            self._s["finished_at"] = time.time()
            self._s["result"] = result
            self._s["error"] = error
            self._s["state"] = ERROR if error else (STOPPED if self._stop.is_set() else DONE)
