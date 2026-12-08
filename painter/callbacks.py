"""ADK callbacks that make the paint -> critique loop iterative and failure-tolerant.

Where each one runs and why:

  LoopAgent   before_agent   init_run_state      fresh state, archive old PNGs, subject from the user message
  Painter     before_agent   painter_begin_turn  iteration counter, checkpoint, reset per-turn counters
              before_model   painter_show_canvas show the CURRENT canvas (with grid) on every model call
              before_tool    painter_guard_tool  plan-first rule, per-turn tool budget
              after_tool     painter_track_tool  error counting + "wrap up" hint
              after_agent    painter_save        render -> paintings/drawingNNN.png (atomic), history, rollback on failure
  Critic      before_agent   critic_begin_turn   reset per-turn critic state (never returns content, see note)
              before_model   critic_show_painting show the SAVED PNG (with rulers)
              after_agent    critic_finish_turn  fallback if the critic never called submit_critique
  LoopAgent   after_agent    finalize_run        stop reason + run_summary.json
"""
from __future__ import annotations

import json
import logging
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from google.genai import types

from . import canvas, config, store

if TYPE_CHECKING:  # typing only; keeps this module cheap to import
    from google.adk.agents.callback_context import CallbackContext
    from google.adk.models.llm_request import LlmRequest
    from google.adk.tools.base_tool import BaseTool
    from google.adk.tools.tool_context import ToolContext

logger = logging.getLogger("painter.callbacks")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def painting_path(iteration: int) -> Path:
    return Path(config.PAINTINGS_DIR) / config.PAINTING_FILENAME.format(iteration=iteration)


def _update_sidecar(iteration: int, **fields) -> None:
    """Merge `fields` into paintings/drawingNNN.json (painter note, critique...) for the dashboard.

    Only written when the PNG exists, so a sidecar never exists without its image. Failures are logged,
    never raised: the sidecar is a convenience and must not break the loop.
    """
    png = painting_path(iteration)
    path = png.with_suffix(".json")
    if not png.is_file():
        return
    try:
        data = {}
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = {}
        data.update(fields)
        data["iteration"] = iteration
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        logger.exception("could not write sidecar for iteration %s", iteration)


def _user_text(callback_context) -> str:
    content = getattr(callback_context, "user_content", None)
    parts = getattr(content, "parts", None) or []
    return " ".join(p.text.strip() for p in parts if getattr(p, "text", None)).strip()


def _append_user_parts(llm_request, parts) -> None:
    """Add parts to the request's last user turn without mutating shared Content objects."""
    contents = llm_request.contents
    last = contents[-1] if contents else None
    if (last is not None and last.role == "user"
            and not any(getattr(p, "function_response", None) for p in (last.parts or []))):
        contents[-1] = types.Content(role="user", parts=list(last.parts or []) + list(parts))
    else:
        contents.append(types.Content(role="user", parts=list(parts)))


def _image_parts(caption: str, png: Optional[bytes]):
    parts = [types.Part(text=caption)]
    if png:
        parts.append(types.Part.from_bytes(data=png, mime_type="image/png"))
    return parts


# --------------------------------------------------------------------------- #
# Loop-level
# --------------------------------------------------------------------------- #
def init_run_state(callback_context: "CallbackContext") -> Optional[types.Content]:
    """Start a fresh painting run: reset state and archive the previous run's files."""
    state = callback_context.state
    subject = _user_text(callback_context) or state.get(store.SUBJECT) or config.DEFAULT_SUBJECT
    store.reset_run_state(state, subject)

    out = Path(config.PAINTINGS_DIR)
    out.mkdir(parents=True, exist_ok=True)
    old = (sorted(out.glob("round_*.png")) + sorted(out.glob("round_*.json"))
           + [p for p in [out / "run_summary.json"] if p.exists()])
    if old:
        dest = out / "archive" / datetime.now().strftime("%Y%m%d-%H%M%S")
        dest.mkdir(parents=True, exist_ok=True)
        for p in old:
            shutil.move(str(p), str(dest / p.name))
    return None


def finalize_run(callback_context: "CallbackContext") -> Optional[types.Content]:
    """Record why the loop ended and write paintings/run_summary.json."""
    state = callback_context.state
    crit = state.get(store.CRITIQUE) or {}
    reason = "approved" if crit.get("satisfied") else "max_iterations"
    state[store.STOP_REASON] = reason
    summary = {
        "subject": state.get(store.SUBJECT),
        "stop_reason": reason,
        "iterations": state.get(store.ITERATION, 0),
        "final_painting": state.get(store.PAINTING_PATH),
        "final_score": crit.get("score"),
        "history": state.get(store.HISTORY) or [],
    }
    try:
        (Path(config.PAINTINGS_DIR) / "run_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError:
        logger.exception("could not write run_summary.json")
    return None


# --------------------------------------------------------------------------- #
# Painter
# --------------------------------------------------------------------------- #
def painter_begin_turn(callback_context: "CallbackContext") -> Optional[types.Content]:
    state = callback_context.state
    state[store.ITERATION] = int(state.get(store.ITERATION, 0)) + 1
    state[store.LAYERS_CHECKPOINT] = list(state.get(store.LAYERS) or [])  # rollback point
    state[store.TOOL_CALLS] = 0
    state[store.TURN_ERRORS] = 0
    state[store.PAINTER_NOTES] = ""
    # remember last critique so the critic can check it was addressed
    crit = state.get(store.CRITIC_FEEDBACK)
    if crit:
        state[store.PREVIOUS_CRITIQUE] = crit
    return None


def painter_show_canvas(callback_context: "CallbackContext",
                        llm_request: "LlmRequest") -> Optional[object]:
    """Attach the current canvas (grid overlay) to every painter model call."""
    state = callback_context.state
    layers = store.get_layers(state)
    it = int(state.get(store.ITERATION, 1))
    try:
        png = canvas.to_png_bytes(canvas.add_grid(canvas.render_layers(layers)))
        caption = (f"[Iteration {it}/{config.MAX_ITERATIONS}] CURRENT CANVAS "
                   f"({'blank' if not layers else f'{len(layers)} layers'}). "
                   f"Shown {config.VIEW_SCALE}x enlarged; coordinates are in canvas units (0-{config.CANVAS_SIZE}). Grid lines every {config.GRID_STEP // 2}, labelled every {config.GRID_STEP}; the grid is not part of the painting.")
    except Exception:  # noqa: BLE001
        logger.exception("could not render canvas for painter")
        png, caption = None, "[The canvas image could not be rendered; rely on the layer list.]"
    _append_user_parts(llm_request, _image_parts(caption, png))
    return None


def painter_guard_tool(tool: "BaseTool", args: dict, tool_context: "ToolContext") -> Optional[dict]:
    """Enforce plan-first and a per-turn tool-call budget. Returning a dict skips the tool."""
    from .tools import DRAWING_TOOL_NAMES  # local import: tools needs ADK at import time

    state = tool_context.state
    n = int(state.get(store.TOOL_CALLS, 0)) + 1
    state[store.TOOL_CALLS] = n
    if n > config.MAX_TOOL_CALLS_PER_TURN:
        return {"status": "error",
                "message": "Tool-call budget for this iteration is used up. Stop drawing now and reply "
                           "with a 2-3 sentence summary."}
    if tool.name in DRAWING_TOOL_NAMES and not state.get(store.PLAN):
        return {"status": "error",
                "message": "Call set_plan first (steps + palette), then draw."}
    return None


def painter_track_tool(tool: "BaseTool", args: dict, tool_context: "ToolContext",
                       tool_response: dict) -> Optional[dict]:
    state = tool_context.state
    if isinstance(tool_response, dict) and tool_response.get("status") == "error":
        errs = int(state.get(store.TURN_ERRORS, 0)) + 1
        state[store.TURN_ERRORS] = errs
        if errs >= config.MAX_ERRORS_PER_TURN:
            return {**tool_response,
                    "hint": f"{errs} tool errors this iteration. Re-read the tool docs, simplify, "
                            "or finish with what you have."}
    return None


def painter_save(callback_context: "CallbackContext") -> Optional[types.Content]:
    """Persist the painting to paintings/drawingNNN.png and record it in state.

    If rendering/saving fails, roll back to the checkpoint taken at the start of the turn and
    save that instead, so the critic always receives a valid image.
    """
    state = callback_context.state
    it = int(state.get(store.ITERATION, 1))
    path = painting_path(it)
    rolled_back = False
    try:
        canvas.save_png_atomic(canvas.render_layers(store.get_layers(state)), path)
        canvas.load_png(path)  # validate what we wrote
    except Exception:  # noqa: BLE001
        logger.exception("saving iteration %s failed; rolling back to checkpoint", it)
        state[store.LAYERS] = list(state.get(store.LAYERS_CHECKPOINT) or [])
        rolled_back = True
        try:
            canvas.save_png_atomic(canvas.render_layers(store.get_layers(state)), path)
            canvas.load_png(path)
        except Exception:  # noqa: BLE001
            logger.exception("rollback save failed too")
            state[store.PAINTING_PATH] = ""
            return None

    state[store.PAINTING_PATH] = str(path)
    history = list(state.get(store.HISTORY) or [])
    history.append({"iteration": it, "path": str(path), "layers": len(store.get_layers(state)),
                    "rolled_back": rolled_back,
                    "painter_notes": (state.get(store.PAINTER_NOTES) or "")[:500]})
    state[store.HISTORY] = history
    _update_sidecar(it, layers=len(store.get_layers(state)), rolled_back=rolled_back,
                    painter_notes=(state.get(store.PAINTER_NOTES) or "")[:800])
    return None


# --------------------------------------------------------------------------- #
# Critic
# --------------------------------------------------------------------------- #
def critic_begin_turn(callback_context: "CallbackContext") -> Optional[types.Content]:
    """Reset per-turn critic state.

    NOTE: this must return None. In ADK, returning Content from a before_agent_callback
    ends the whole invocation (it would kill the loop). If the PNG is missing, the critic still
    runs: critic_show_painting re-renders from the layers (a blank canvas gets a low score).
    """
    state = callback_context.state
    state[store.CRITIC_TEXT] = ""
    path = state.get(store.PAINTING_PATH)
    if not path or not Path(path).is_file():
        logger.warning("no saved painting for iteration %s; critic will see a re-render",
                       state.get(store.ITERATION))
    return None


def critic_show_painting(callback_context: "CallbackContext",
                         llm_request: "LlmRequest") -> Optional[object]:
    """Attach the saved PNG (with edge rulers) so the critic judges exactly what was saved."""
    state = callback_context.state
    it = int(state.get(store.ITERATION, 1))
    path = state.get(store.PAINTING_PATH)
    try:
        img = canvas.load_png(path)
        src = Path(path).name
    except Exception:  # noqa: BLE001
        logger.exception("critic could not read %s; re-rendering from layers", path)
        img = canvas.render_layers(store.get_layers(state))
        src = "re-rendered from layers"
    png = canvas.to_png_bytes(canvas.add_rulers(img))
    caption = (f"[Iteration {it}/{config.MAX_ITERATIONS}] THE PAINTING TO REVIEW ({src}). "
               f"Shown {config.VIEW_SCALE}x enlarged; edge rulers show canvas units (0-{config.CANVAS_SIZE}) and are not part of the painting.")
    _append_user_parts(llm_request, _image_parts(caption, png))
    return None


def critic_finish_turn(callback_context: "CallbackContext") -> Optional[types.Content]:
    """If the critic never called submit_critique, still hand the painter something usable."""
    state = callback_context.state
    crit = state.get(store.CRITIQUE) or {}
    it = int(state.get(store.ITERATION, 0))
    if crit.get("iteration") != it:
        text = (state.get(store.CRITIC_TEXT) or "").strip() or \
            "The critic gave no structured review. Re-examine proportions, placement of parts and polish."
        state[store.CRITIQUE] = {"iteration": it, "score": 0, "satisfied": False, "summary": text[:500],
                                 "strengths": [], "improvements": [text[:400]]}
        state[store.CRITIC_FEEDBACK] = store.format_critique(state[store.CRITIQUE])
        crit = state[store.CRITIQUE]
    _update_sidecar(it, critique=crit)
    return None
