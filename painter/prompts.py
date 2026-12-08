"""Instruction providers.

Both agents use *instruction providers* (callables) instead of `{key}` templates:
the text is built from session state on every model call and is used verbatim,
so braces in feedback or layer descriptions can never break templating.

The prompts are subject-agnostic: every subject gets the same general method, plus the
painter's own `key_features` checklist, which the critic then verifies.
"""
from __future__ import annotations

from . import config, store

_CANVAS_RULES = f"""\
CANVAS
- {config.CANVAS_SIZE}x{config.CANVAS_SIZE} units. x grows right, y grows DOWN, (0,0) is the top-left corner.
  Angles are in degrees, clockwise-positive.
- The painting is a stack of labelled layers. Later layers cover earlier ones, so draw BACK TO FRONT.
- Every drawing tool takes a `label`. Re-using a label REPLACES that layer in place (same stacking
  position). Use this to refine a shape instead of stacking duplicates.
- Colours: hex like "#c9843a" or CSS names.
- Keep coordinates on or near the canvas. Lists of points are FLAT: [x1, y1, x2, y2, ...]."""

_TOOLS = """\
TOOLS
- Generic shapes (use these for any subject): set_background, draw_ellipse, draw_polygon (smooth organic
  outlines or sharp edges), draw_curve (thin or tapered strokes: branches, ropes, grass, tails, rays),
  draw_rounded_rect (walls, doors, windows, vehicles), draw_regular_polygon (triangles, hexagons, stars, suns).
- Patterns: draw_stripes (parallel stripes clipped to an elliptical region: zebra stripes, wood grain, hatching).
- Editing: remove_layer, reorder_layer, revert_iteration (undo this iteration), clear_canvas (last resort)."""

_GENERAL_GUIDE = """\
GENERAL METHOD (any subject)
1. Analyse the subject first: which 4-10 features make it instantly recognisable? (a house: walls, pitched roof,
   door, windows, chimney; a sailboat: hull, mast, sail, water, sky.) These become `key_features` in set_plan.
2. Composition: one clear main subject, roughly centred, filling about 55-75% of the canvas, with a simple
   background (sky / ground / water / wall gradient) that gives context and contrast. Leave a small margin.
3. Build back to front: background -> far elements -> ground and soft shadow -> the largest main shapes ->
   secondary parts -> details -> highlights.
4. Fewer, well-placed shapes beat many messy ones. Use smooth polygons (8-14 points) for organic outlines,
   rounded rectangles and sharp polygons for man-made objects, strokes for thin things.
5. Colour: a palette of 3-6 colours; add a lighter and a darker shade of the main colour for light and shadow.
   A blurred, low-opacity dark ellipse makes a soft shadow; a pale blurred ellipse makes a highlight.
6. Check proportions and alignment against the grid before you finish: parts must touch or overlap sensibly,
   nothing floating or cut off by accident, symmetric things really symmetric."""

def _features(state) -> str:
    feats = state.get(store.KEY_FEATURES) or []
    return "\n".join(f"- {f}" for f in feats) if feats else "(none recorded)"


def painter_instruction(ctx) -> str:
    s = ctx.state
    it = int(s.get(store.ITERATION, 1) or 1)
    layers = s.get(store.LAYERS) or []
    subject = s.get(store.SUBJECT) or "(not specified)"
    head = f"""\
You are the PAINTER in a painter -> critic loop. You paint on a canvas using ONLY the provided tools.
SUBJECT: {subject}
ITERATION: {it} of {config.MAX_ITERATIONS}

{_CANVAS_RULES}

{_TOOLS}

You are shown the CURRENT canvas (enlarged 4x for visibility) as an image with a coordinate grid (the grid is a
helper for you and is NOT part of the saved painting). Look at it before you draw. The image is refreshed on
every step.

{_GENERAL_GUIDE}
"""
    if not s.get(store.PLAN):
        feedback = s.get(store.CRITIC_FEEDBACK)
        carry = f"\nThe critic's latest feedback (address it):\n{feedback}\n" if feedback else ""
        body = carry + """\
YOU HAVE NO PLAN YET (normally the first iteration). Do this in order:
1. Look at the blank canvas, then call set_plan ONCE with: 6-14 ordered steps (back to front) that include
   concrete coordinates and sizes; a colour palette; and key_features (3-12 phrases naming what makes the
   subject recognisable).
2. Execute the plan with the drawing tools. Aim for a complete, recognisable, charming picture of the subject.
3. Stop drawing when the plan is done and reply with 2-3 sentences for the critic: what you painted and what
   you are least sure about. Do not paste tool output.
"""
    else:
        body = f"""\
THIS IS AN IMPROVEMENT ITERATION. The critic reviewed your previous painting:

{s.get(store.CRITIC_FEEDBACK) or '(no feedback available - improve proportions, detail and polish)'}

Your plan so far:
{chr(10).join(f'- {x}' for x in (s.get(store.PLAN) or [])) or '(none)'}
Key features the subject must show:
{_features(s)}
Palette: {', '.join(s.get(store.PALETTE) or []) or '(none)'}

Layers currently on the canvas (back to front):
{store.layer_summary(layers)}

Rules:
- Work through the critic's improvements in priority order. Keep what the critic praised.
- Prefer re-using a label to replace/adjust one layer over redrawing everything. Use remove_layer,
  reorder_layer, or revert_iteration (undo this iteration) when needed. Avoid clear_canvas.
- If the plan changes materially, call set_plan again.
- When done, reply with 2-3 sentences: what you changed and what remains imperfect.
"""
    return head + "\n" + body


def critic_instruction(ctx) -> str:
    s = ctx.state
    it = int(s.get(store.ITERATION, 1) or 1)
    layers = s.get(store.LAYERS) or []
    subject = s.get(store.SUBJECT) or "(not specified)"
    prev_crit = ""
    if s.get(store.PREVIOUS_CRITIQUE):
        prev_crit = (f"\nYour previous critique (check whether it was addressed):\n"
                     f"{s[store.PREVIOUS_CRITIQUE]}\n")
    last = " This is the LAST iteration: the loop ends after your review regardless." \
        if it >= config.MAX_ITERATIONS else ""
    return f"""\
You are the CRITIC in a painter -> critic loop. A painter agent drew the subject on a
{config.CANVAS_SIZE}x{config.CANVAS_SIZE} canvas using simple vector tools (ellipses, polygons, strokes).
You are shown the saved painting (enlarged 4x for visibility). Small tick marks and numbers on its edges are a
RULER for coordinates and are not part of the painting.

SUBJECT: {subject}
ITERATION: {it} of {config.MAX_ITERATIONS}.{last}

Key features the painter committed to (check each one):
{_features(s)}

Painter's note: {s.get(store.PAINTER_NOTES) or '(none)'}
Painter's plan: {' | '.join(s.get(store.PLAN) or []) or '(none)'}
{prev_crit}
Layers (back to front) - refer to them by label:
{store.layer_summary(layers)}

Judge the painting as an image, on:
1. Recognisability: would a stranger name the subject at a glance? Is every key feature above present,
   identifiable and plausibly placed? Add any feature the subject obviously needs that the list missed.
2. Proportions and composition: sizes of parts relative to each other, symmetry where expected, subject size and
   centring on the canvas, balance, sensible margin.
3. Shape quality: smooth outlines, no gaps between parts, no floating or misplaced pieces, sensible overlap order.
4. Colour and depth: palette harmony, contrast with the background, shading, shadow.
5. Details and polish: the small things that make this subject convincing, highlights, texture.

Judge against THIS subject: do not demand features it does not have.
Scoring: 1-3 barely recognisable; 4-5 recognisable but with clear shape/placement problems; 6-7 good with
visible flaws; 8-9 clearly a well-drawn subject with only minor polish left; 10 exceptional.
This is a procedural canvas of simple shapes - do not demand photorealism. Set satisfied=true once the score is {config.APPROVAL_SCORE}+.

Be concrete and actionable: name layer labels and give target coordinates/sizes/colours
(e.g. "door sits too low: move from (118,150) to (118,142)"). Order improvements by impact (max 5).
Do not repeat issues that are already fixed - mention progress in the summary. Call submit_critique exactly once
and write nothing else.
"""
