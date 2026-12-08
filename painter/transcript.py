"""Full Painter <-> Critic conversation log (paintings/conversation_log.md).

One file per run, written as the run progresses. It records, for every round: what each agent was given
(subject, the critic's feedback, which image), every tool call with its full arguments and result, the
painter's closing note and the critic's complete structured critique.

Every function here swallows I/O errors: a log problem must never break a painting run.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from . import config

logger = logging.getLogger("painter.transcript")
MAX_FIELD = 4000   # a single logged value (e.g. one tool result) is cut after this many characters


def path() -> Path:
    return Path(config.PAINTINGS_DIR) / config.TRANSCRIPT_FILENAME


def _write(text: str, mode: str = "a") -> None:
    try:
        p = path()
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open(mode, encoding="utf-8") as f:
            f.write(text.rstrip("\n") + "\n")
    except OSError:
        logger.exception("could not write the conversation log")


def _clip(text: str) -> str:
    return text if len(text) <= MAX_FIELD else text[:MAX_FIELD] + f" ... [{len(text) - MAX_FIELD} more characters]"


def _json(value) -> str:
    try:
        return _clip(json.dumps(value, ensure_ascii=False, default=str))
    except (TypeError, ValueError):
        return _clip(str(value))


def stamp() -> str:
    return datetime.now().strftime("%H:%M:%S")


def start(subject: str) -> None:
    """Begin a fresh log (the previous one has already been archived)."""
    _write(f"# Painter / Critic conversation log\n\n"
           f"- Started: {datetime.now().isoformat(timespec='seconds')}\n"
           f"- Canvas: {config.CANVAS_SIZE}x{config.CANVAS_SIZE}, at most {config.MAX_ITERATIONS} rounds\n"
           f"- Subject prompt: {subject}\n", mode="w")


def section(title: str, *lines: str) -> None:
    _write(f"\n## {title}\n" + "\n".join(lines))


def note(agent: str, text: str) -> None:
    _write(f"[{stamp()}] **{agent}**: {text}")


def format_event(event) -> list:
    """Turn one ADK event into log lines (agent text, tool calls with full args, tool results)."""
    author = getattr(event, "author", "") or "?"
    lines = []
    err = getattr(event, "error_message", None)
    if err:
        lines.append(f"[{stamp()}] **{author}** MODEL ERROR: {err}")
    parts = getattr(getattr(event, "content", None), "parts", None) or []
    text = " ".join(p.text.strip() for p in parts if getattr(p, "text", None)).strip()
    if text:
        lines.append(f"[{stamp()}] **{author}** says: {_clip(text)}")
    for call in (event.get_function_calls() or []):
        lines.append(f"[{stamp()}] **{author}** calls `{call.name}` {_json(dict(call.args or {}))}")
    for resp in (event.get_function_responses() or []):
        lines.append(f"[{stamp()}] tool result `{resp.name}`: {_json(resp.response)}")
    return lines


def log_event(event) -> None:
    lines = format_event(event)
    if lines:
        _write("\n".join(lines))


def finish(result: Optional[dict], stopped: bool = False) -> None:
    result = result or {}
    reason = "stopped by the user" if stopped else result.get("stop_reason", "?")
    _write(f"\n## Run finished\n"
           f"- Stop reason: {reason}\n- Rounds completed: {result.get('iterations', '?')}\n"
           f"- Final score: {result.get('final_score')}\n- Final image: {result.get('final_painting')}\n"
           f"- Ended: {datetime.now().isoformat(timespec='seconds')}")
