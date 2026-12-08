"""Shared-state schema and helpers.

Everything the two agents exchange lives in the ADK session state under the
keys below. State values are plain JSON types so any SessionService works.

Rule: never mutate a state value in place; always assign a new object
(`state[KEY] = new_value`) so ADK records the change as a state delta.
"""
from __future__ import annotations

# --- keys ------------------------------------------------------------------ #
SUBJECT = "subject"                      # str: what to paint (from the user)
ITERATION = "iteration"                  # int: 1-based current loop iteration
LAYERS = "layers"                        # list[dict]: the painting, back to front
LAYERS_CHECKPOINT = "layers_checkpoint"  # layers at the start of the painter's turn
PLAN = "plan"                            # list[str]: painter's plan
PALETTE = "palette"                      # list[str]: "name=#hex"
KEY_FEATURES = "key_features"            # list[str]: what makes the subject recognisable (critic checks these)
PAINTING_PATH = "current_painting_path"  # str: latest saved PNG
PAINTER_NOTES = "painter_notes"          # str: painter's closing note (output_key)
CRITIQUE = "critique"                    # dict: latest structured critique
CRITIC_FEEDBACK = "critic_feedback"      # str: critique formatted for the painter
CRITIC_TEXT = "critic_text"              # str: critic free text (fallback only)
PREVIOUS_CRITIQUE = "previous_critique"  # str: feedback the painter acted on this turn
HISTORY = "history"                      # list[dict]: one entry per iteration
TOOL_CALLS = "turn_tool_calls"           # int: painter tool calls this turn
TURN_ERRORS = "turn_errors"              # int: painter tool errors this turn
STOP_REASON = "stop_reason"              # "approved" | "max_iterations" | ""


def reset_run_state(state, subject: str) -> None:
    """Start a fresh painting run."""
    state[SUBJECT] = subject
    state[ITERATION] = 0
    state[LAYERS] = []
    state[LAYERS_CHECKPOINT] = []
    state[PLAN] = []
    state[PALETTE] = []
    state[KEY_FEATURES] = []
    state[PAINTING_PATH] = ""
    state[PAINTER_NOTES] = ""
    state[CRITIQUE] = {}
    state[CRITIC_FEEDBACK] = ""
    state[CRITIC_TEXT] = ""
    state[PREVIOUS_CRITIQUE] = ""
    state[HISTORY] = []
    state[TOOL_CALLS] = 0
    state[TURN_ERRORS] = 0
    state[STOP_REASON] = ""


def get_layers(state) -> list:
    return list(state.get(LAYERS) or [])


def find_layer(layers, label):
    for i, layer in enumerate(layers):
        if layer["label"] == label:
            return i
    return None


def layer_summary(layers, limit: int = 80) -> str:
    """Compact back-to-front listing so agents can refer to layers by label."""
    if not layers:
        return "(canvas is empty)"
    shown = layers[-limit:]
    lines = [f"{i}. {l['label']}: {l['desc']}"
             for i, l in enumerate(shown, start=len(layers) - len(shown) + 1)]
    if len(layers) > len(shown):
        lines.insert(0, f"... {len(layers) - len(shown)} earlier layers omitted ...")
    return "\n".join(lines)


def format_critique(c: dict) -> str:
    """Critique dict -> text for the painter's prompt."""
    if not c:
        return "(no critique yet)"
    lines = [f"Score: {c.get('score', '?')}/10 - {c.get('summary', '')}".strip()]
    if c.get("strengths"):
        lines.append("What works (keep it):")
        lines += [f"  + {s}" for s in c["strengths"]]
    if c.get("improvements"):
        lines.append("What to improve (priority order):")
        lines += [f"  {i}. {s}" for i, s in enumerate(c["improvements"], 1)]
    return "\n".join(lines)
