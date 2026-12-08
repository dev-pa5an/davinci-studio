"""Run the painting loop once (shared by run.py and the dashboard).

ADK imports are lazy so this module can be imported (and unit-tested) without ADK installed.
"""
from __future__ import annotations

from typing import Callable, Optional

from . import config, store, transcript

USER_ID = "user"


def _emit_event(event, emit: Callable[[dict], None]) -> None:
    """Turn one ADK event into zero or more small progress dicts: {agent, kind, text}.

    The same event is also written in full to the conversation log (transcript.py).
    """
    transcript.log_event(event)
    author = getattr(event, "author", "") or ""
    err = getattr(event, "error_message", None)
    if err:
        emit({"agent": author, "kind": "error", "text": f"model error: {err}"})
    for call in (event.get_function_calls() or []):
        label = (call.args or {}).get("label", "")
        emit({"agent": author, "kind": "tool", "text": f"{call.name} {label}".strip()})
    for resp in (event.get_function_responses() or []):
        r = resp.response or {}
        if resp.name == "submit_critique":
            verdict = "approved" if r.get("approved") else "needs work"
            emit({"agent": author, "kind": "critique",
                  "text": f"score {r.get('score')}/10 - {verdict} {r.get('note', '')}".strip()})
        elif r.get("status") == "error":
            emit({"agent": author, "kind": "error", "text": f"{resp.name}: {r.get('message')}"})
    if author == "painter" and event.is_final_response():
        parts = getattr(getattr(event, "content", None), "parts", None) or []
        text = " ".join(p.text for p in parts if getattr(p, "text", None)).strip()
        if text:
            emit({"agent": author, "kind": "note", "text": text})


async def run_painting(subject: str, emit: Optional[Callable[[dict], None]] = None,
                       should_stop: Optional[Callable[[], bool]] = None) -> dict:
    """Run painter -> critic until approval or max iterations. Returns a result summary dict.

    emit(event_dict) is called with progress; should_stop() is polled between events, so a stop request
    takes effect after the current model/tool step finishes.
    """
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types

    from .agent import root_agent

    emit = emit or (lambda e: None)
    should_stop = should_stop or (lambda: False)

    sessions = InMemorySessionService()
    session = await sessions.create_session(app_name=config.APP_NAME, user_id=USER_ID)
    runner = Runner(agent=root_agent, app_name=config.APP_NAME, session_service=sessions)
    message = types.Content(role="user", parts=[types.Part(text=subject)])

    stopped = False
    events = runner.run_async(user_id=USER_ID, session_id=session.id, new_message=message)
    try:
        async for event in events:
            _emit_event(event, emit)
            if should_stop():
                stopped = True
                break
    finally:
        aclose = getattr(events, "aclose", None)
        if aclose:
            await aclose()

    final = await sessions.get_session(app_name=config.APP_NAME, user_id=USER_ID, session_id=session.id)
    state = getattr(final, "state", None) or {}
    crit = state.get(store.CRITIQUE) or {}
    result = {
        "subject": subject,
        "iterations": int(state.get(store.ITERATION, 0) or 0),
        "stop_reason": "stopped" if stopped else (state.get(store.STOP_REASON) or "max_iterations"),
        "approved": bool(crit.get("satisfied")) and not stopped,
        "final_score": crit.get("score"),
        "final_painting": state.get(store.PAINTING_PATH) or "",
        "critique": crit,
    }
    transcript.finish(result, stopped=stopped)
    return result
