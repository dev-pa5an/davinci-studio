# Painter + Critic: an iterative multi-agent painting system (Google ADK)

Two ADK agents paint a picture together on a **200 x 200 canvas**:

* **Painter** (`LlmAgent`) plans the picture, then draws it by calling drawing tools.
* **Critic** (`LlmAgent`) looks at the saved image, scores it, lists what works and what to fix, and either
  hands the feedback back to the Painter or **stops the process**.

A `LoopAgent([painter, critic])` repeats this until the Critic stops it or **30 rounds** are reached.
Every round saves its image as `round_001.png`, `round_002.png`, ... so the progression can be watched, and the
whole Painter/Critic conversation is written to `conversation_log.md`.

---

## 1. Subject prompt

The subject lives in [`subject.txt`](subject.txt) and is used by default:

>A beautiful wooden sailing boat travelling across a calm
tropical ocean during sunset.

>The boat has a curved dark-brown wooden hull, a tall central
mast, two large triangular sails (one cream and one orange),
and several ropes connecting the sails to the mast.

>Add gentle blue ocean waves with lighter highlights, a large
golden-orange setting sun behind the boat, a small tropical
island with two palm trees in the distance, and a gradient
sky transitioning from warm orange to deep purple.

>Use a polished vector storybook illustration style, balanced
composition, smooth organic shapes, rich colours, subtle
shadows, and clean layering.

Why this subject: it is made of shapes the tools draw well (rectangles, triangles, ellipses, a gradient), it has a
checklist of clearly visible parts that the Critic can verify, and it is complex enough that the first attempt
is usually imperfect, so there is something to improve over several rounds. The system itself is
**subject-agnostic**: pass any other prompt on the command line or type it into the dashboard.

---

## 2. How to run

Requires Python 3.10+ and a model served through LiteLLM that supports **image input and tool calling** (the
project is configured for the Lehmus OpenAI-compatible endpoint, see `painter/models.py`).

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # then put your key in it: LEHMUS_API_KEY=...

python run.py                      # paints the subject in subject.txt
python run.py "a red sailboat at dawn"    # or any other subject
streamlit run dashboard.py         # optional web UI (see section 8)
```

Optional environment variables: `LEHMUS_MODEL`, `LEHMUS_API_BASE`, `PAINTINGS_DIR` (output folder, default
`paintings/`), `MAX_SUBJECT_CHARS`. Limits such as the number of rounds are in `painter/config.py`.

### What a run produces (all in `paintings/`)

| File | Content |
|---|---|
| `round_001.png`, `round_002.png`, ... | the canvas after each round (200 x 200 PNG) |
| `conversation_log.md` | the full Painter/Critic conversation: what each agent received, every tool call with its arguments and result, the Painter's closing notes, the Critic's complete structured critique |
| `round_NNN.json` | small per-round metadata (critique, painter note), used by the dashboard |
| `run_summary.json` | subject, stop reason, number of rounds, final score |

Starting a new run moves the previous run's files into `paintings/archive/<timestamp>/`, so nothing is lost
and a run's folder never mixes two runs.

---

## 3. Requirements checklist

| Task requirement | How it is met | Where |
|---|---|---|
| Two ADK agent instances with distinct roles | `painter` and `critic` are `LlmAgent`s with separate instructions, tools and state keys | `painter/agent.py`, `prompts.py` |
| 200 x 200 canvas | `CANVAS_SIZE = 200`; every saved PNG is exactly 200 x 200 (validated on save) | `config.py`, `canvas.py` |
| At least three drawing tools | seven: `set_background`, `draw_ellipse`, `draw_polygon`, `draw_curve`, `draw_rounded_rect`, `draw_regular_polygon`, `draw_stripes` (all paint many pixels per call), plus layer-editing tools | `tools.py` |
| Painter receives feedback and improves | the Critic's critique is stored in shared state and injected into the Painter's instruction every round | `tools.py` (`submit_critique`), `prompts.py` |
| Painter sees the canvas | a `before_model_callback` attaches the current canvas as an image part to **every** Painter model call | `callbacks.py` (`painter_show_canvas`) |
| Critic gets the actual image | a `before_model_callback` attaches the saved `round_NNN.png` (read back from disk) as an image part | `callbacks.py` (`critic_show_painting`) |
| One round = Painter, then Critic | `LoopAgent(sub_agents=[painter, critic])` | `agent.py` |
| Image saved every round, numbered | `round_001.png`, `round_002.png`, ... written by an `after_agent_callback` | `callbacks.py` (`painter_save`) |
| Stop on the Critic's decision or after 30 rounds | `submit_critique(satisfied=True)` sets `actions.escalate`, which ends the `LoopAgent`; `max_iterations=30` is the hard cap | `tools.py`, `agent.py`, `config.py` |
| ADK-native orchestration, no manual loop | the only loop is the `LoopAgent`; `runner.py` makes **one** `run_async` call and just streams its events | `agent.py`, `runner.py` |
| Full conversation log | `conversation_log.md`, written live | `transcript.py` |
| Pinned `requirements.txt` | yes (see the note in section 7) | `requirements.txt` |
| README with run instructions, subject, design decisions, observations | this file | |

---

## 4. Architecture

```
                         LoopAgent "painting_loop"  (max_iterations = 30)
                    +------------------------------------------------------+
   user subject --> |  round N                                              |
                    |   1. painter  (LlmAgent)                              |
                    |        sees: current canvas image + critic feedback   |
                    |        does: set_plan, draw_* tools  -> layers        |
                    |        after: render + save round_NNN.png             |
                    |   2. critic   (LlmAgent)                              |
                    |        sees: the saved round_NNN.png                  |
                    |        does: submit_critique(...)                     |
                    |        satisfied?  yes -> escalate -> loop ends       |
                    |                    no  -> feedback goes to painter    |
                    +------------------------------------------------------+
```

**Pattern: Generator-Critic in a `LoopAgent`** (a refinement loop). It maps one-to-one onto the task: a
producer, a reviewer that sees the output, a feedback channel between them, and two termination conditions.
ADK provides all of it natively: `LoopAgent` repeats its sub-agents, `max_iterations` is the cap, and a tool
setting `escalate = True` ends the loop early. That is exactly what ADK's built-in `exit_loop` tool does; I use
a custom `submit_critique` tool that records the structured critique **and** escalates in one call, so the
critique and the stop decision can never disagree.

**Shared state.** The agents communicate only through ADK session state (`painter/store.py`): `subject`,
`iteration`, `layers` (the painting as data), `plan`, `palette`, `key_features`, `current_painting_path`,
`painter_notes`, `critique`, `critic_feedback`, `history`. State values are always replaced, never mutated in
place, so ADK records every change.

**The Critic's stop is final.** If it calls `submit_critique(satisfied=True)` the loop ends, whatever the score.
The prompt tells it to stop only at a score of 8 or more (`APPROVAL_SCORE`). The one safety exception: approving an
*empty* canvas is ignored, because there is nothing to approve.

### How the agents "see"

ADK passes images to a model as `types.Part` objects with `inline_data`; LiteLLM converts them to the OpenAI
vision format. `painter_show_canvas` and `critic_show_painting` (`before_model_callback`s) append a PNG part to the
last user message right before each model call:

* The **Painter** gets the current canvas **with a coordinate grid** (labelled in canvas units), refreshed on
  every call, so after each tool call it sees what it just drew and can place the next shape accurately.
* The **Critic** gets the exact file saved to disk (with edge rulers, so it can name coordinates in its advice).
  If the file cannot be read it falls back to re-rendering from the state.
* Both views are enlarged 4x (the saved file stays a clean 200 x 200), because details are hard to judge at
  200 px. The grid and rulers exist only in these views, never in the saved image.

---

## 5. Tools and why

The painting is stored as a list of **labelled layers** in state, and the PNG is rendered from it
(`canvas.py`, Pillow, 4x supersampled for smooth edges). Each tool call paints many pixels (a whole shape).

| Tool | Purpose |
|---|---|
| `set_plan` | records the plan (ordered steps), colour palette and **`key_features`** (what makes the subject recognisable). The Critic checks the picture against that list |
| `set_background` | flat colour or vertical gradient (sky, wall) |
| `draw_ellipse` | circles and ovals: hills, suns, wheels, soft shadows (opacity + blur) |
| `draw_polygon` | free-form closed shapes, smooth (organic) or sharp: roofs, silhouettes, sails |
| `draw_curve` | open strokes, optionally tapered: branches, smoke, rigging |
| `draw_rounded_rect` | walls, doors, windows, signs, vehicle bodies |
| `draw_regular_polygon` | triangles, hexagons, stars, suns, pine tiers |
| `draw_stripes` | clipped parallel stripes: hatching, wood grain, markings |
| `remove_layer`, `reorder_layer`, `revert_iteration`, `clear_canvas` | edit the picture instead of redrawing it |
| `submit_critique` | Critic only: score, satisfied flag, summary, strengths, prioritised improvements |

**Why layers instead of raw pixels?** A model cannot reliably write pixel arrays, but it can say "a red triangle
with these three corners". Layers also make refinement cheap: re-using a label *replaces* that layer in place
(same stacking position), so "move the door up 8 units" is one call instead of a repaint. A whole iteration can be
undone, and the render is deterministic.

---

## 6. Callbacks (what makes the loop reliable)

| Where | Callback | Purpose |
|---|---|---|
| Loop, before | `init_run_state` | reset state, read the subject from the user message, archive the previous run, start the log |
| Painter, before agent | `painter_begin_turn` | round counter, rollback checkpoint, reset per-round counters, log what the painter receives |
| Painter, before model | `painter_show_canvas` | attach the current canvas image |
| Painter, before tool | `painter_guard_tool` | `set_plan` must come first; cap of 80 tool calls per round |
| Painter, after tool | `painter_track_tool` | count errors; after 8, tell the painter to wrap up |
| Painter, after agent | `painter_save` | render, **atomically** save `round_NNN.png`, validate it; on a render failure roll back to the checkpoint so the Critic always receives a valid image |
| Critic, before agent | `critic_begin_turn` | reset per-round critic state, log what the critic receives |
| Critic, before model | `critic_show_painting` | attach the saved image |
| Critic, after agent | `critic_finish_turn` | if the Critic never called `submit_critique`, still give the Painter usable feedback |
| Loop, after | `finalize_run` | stop reason and `run_summary.json` |

Other robustness decisions: tools never raise (bad input returns `{"status": "error", "message": ...}` and
changes nothing, so the model can correct itself); every shape is test-rendered before it is committed; prompts are
built by *instruction providers* (functions), so braces in feedback text can never break ADK's `{key}`
templating; and `include_contents="none"` keeps each agent's prompt small, because everything it needs comes
from state plus the injected image.

---

## 7. Design decisions and trade-offs

* **Strict Painter/Critic separation.** The Painter cannot approve its own work and the Critic cannot draw.
  The Critic gets only `submit_critique`, so it cannot "fix" things quietly.
* **`key_features` contract.** The Painter states up front what makes the subject recognisable; the Critic
  grades against that list plus a generic rubric (recognisability, proportions, shape quality, colour, detail).
  This keeps the Critic's feedback specific to *this* subject without hardcoding any subject into the prompts.
* **Concrete feedback.** The Critic must refer to layer labels and canvas coordinates ("move `door` from (100,150)
  to (100,143)"), which the Painter can apply with one tool call because it works in the same coordinate system.
* **No manual orchestration.** `runner.py` calls `run_async` once and reads the event stream. The dashboard
  runs it on a background thread (`jobs.py`) and can ask it to stop; this does not re-enter the agents.
* **Subject-agnostic.** No prompt or tool is specific to one subject.
* **Trade-off: vector shapes, not freehand pixels.** The pictures have a flat-illustration look. Photorealism or
  fine texture is out of reach with this tool set, and the Critic is told not to ask for it.
* **Dependency pins.** `Pillow` and `python-dotenv` are the versions used for development and testing.
  `google-adk==1.37.0`, `litellm==1.110.4` and `streamlit==1.67.0` are released versions, but the development
  sandbox had no network for pip, so **those three could not be install-tested**. After your first successful run,
  `pip freeze > requirements.lock.txt` records the exact working set.

---

## 8. Optional dashboard

`streamlit run dashboard.py`: type a subject, press **Draw**. The agents run in the background; the newest round
appears in the main area with the Critic's score, strengths and suggested fixes, and **every earlier round is
listed in the left sidebar as a clickable thumbnail**. There is a Stop button, an activity log and a PNG download.
It shows the same `round_NNN.png` files as the command-line run.

---

## 9. Tests

```bash
pip install pytest && pytest        # no API key, ADK or Streamlit needed
```

171 tests cover the renderer, every tool (including bad input), all callbacks, the loop semantics (stops on
approval, never exceeds 30 rounds, each round builds on the previous image), the conversation log, the
runner, the job manager and the dashboard logic. ADK, LiteLLM and Streamlit are replaced by small fakes in the
tests (`tests/stubs.py`, `tests/streamlit_stub.py`), so **the tests prove the logic, not that a real model
behaves well**. A scripted, LLM-free scene (`tests/scripted_scene.py`) exercises the tools end to end.

---

## 10. Observations on the Painter's output

- The painter successfully created the main scene, including the boat, sails, sun, ocean, and island. 
- It gradually improved the sail shapes, boat hull, palm leaves, and rigging through several iterations.
- Critic's feedback demands more photorealistic features, even for the visually fulfilled paintings.
- I kept the critic's approval score at 7 so that it can stop at a good painting with imperfect small flaws, and critic has followed it perfectly.

---

## 11. Project layout

```
subject.txt             the subject prompt (default for run.py)
run.py                  command-line runner
dashboard.py            optional Streamlit UI
requirements.txt        pinned dependencies
painter/
  agent.py              LoopAgent + painter + critic (the ADK wiring)
  prompts.py            agent instructions (instruction providers)
  tools.py              painter drawing/editing tools + the critic's submit_critique
  callbacks.py          image injection, guards, saving, rollback, fallbacks
  canvas.py             layer renderer, grid/ruler views, atomic PNG save
  store.py              shared-state keys and helpers
  transcript.py         conversation_log.md writer
  runner.py             one run_async call over the LoopAgent; progress events
  jobs.py, gallery.py   background job + file reader for the dashboard
  models.py, config.py  LiteLLM model, all tunable limits
tests/                  171 tests + fakes
paintings/              output of a run (images, conversation log, summary)
```
