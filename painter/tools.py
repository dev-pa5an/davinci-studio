"""Tools for the painter and the critic.

Design rules (they make the loop robust):
  * Tools NEVER raise. Bad input -> {"status": "error", "message": ...} that
    tells the model how to fix the call.
  * A tool either fully applies or changes nothing: every new layer is
    test-rendered before it is committed to the state.
  * The painting is a list of labelled layers. Re-using a label replaces that
    layer in place (keeps its z-order), which is how the painter refines parts.

NOTE: no `from __future__ import annotations` here - ADK builds the function
schema from the real type hints.
"""
import functools
import logging
import math
import re

from google.adk.tools.tool_context import ToolContext

from . import canvas, config, store
from .canvas import rotate_points

logger = logging.getLogger("ai_painter.tools")

SIZE = config.CANVAS_SIZE
COORD_LO, COORD_HI = -SIZE / 2, SIZE * 1.5


class ToolInputError(ValueError):
    """Raised inside tools for bad input; converted to an error dict."""


def safe_tool(fn):
    """Turn every exception into an error dict the model can act on."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ToolInputError as e:
            return {"status": "error", "message": str(e)}
        except Exception as e:  # noqa: BLE001 - last line of defence
            logger.exception("tool %s crashed", fn.__name__)
            return {"status": "error",
                    "message": f"Unexpected error in {fn.__name__}: {type(e).__name__}: {e}. "
                               "Nothing was changed; try simpler arguments."}
    return wrapper


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #
def _num(v, name, lo, hi):
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ToolInputError(f"{name} must be a number, got {v!r}.")
    if not math.isfinite(f):
        raise ToolInputError(f"{name} must be finite.")
    if not lo <= f <= hi:
        raise ToolInputError(f"{name}={f:g} is out of range [{lo:g}, {hi:g}].")
    return round(f, 2)


def _coord(v, name):
    return _num(v, name, COORD_LO, COORD_HI)


def _color(v, name, allow_empty=False):
    if v is None or str(v).strip() == "":
        if allow_empty:
            return None
        raise ToolInputError(f"{name} is required (hex like '#c9843a' or a CSS color name).")
    try:
        from PIL import ImageColor
        r, g, b = ImageColor.getrgb(str(v).strip())[:3]
    except ValueError:
        raise ToolInputError(f"{name}={v!r} is not a valid color. Use hex like '#c9843a' "
                             "or a CSS color name like 'orange'.")
    return "#%02x%02x%02x" % (r, g, b)


def _points(flat, name, min_points):
    if not isinstance(flat, (list, tuple)):
        raise ToolInputError(f"{name} must be a flat list of numbers: [x1, y1, x2, y2, ...].")
    vals = [_coord(v, f"{name}[{i}]") for i, v in enumerate(flat)]
    if len(vals) % 2:
        raise ToolInputError(f"{name} must contain x,y pairs (even count); got {len(vals)} numbers.")
    n = len(vals) // 2
    if n < min_points:
        raise ToolInputError(f"{name} needs at least {min_points} points; got {n}.")
    if n > config.MAX_POINTS:
        raise ToolInputError(f"{name} has {n} points; the limit is {config.MAX_POINTS}.")
    return [[vals[2 * i], vals[2 * i + 1]] for i in range(n)]


def _style(opacity, blur):
    return _num(opacity, "opacity", 0.05, 1.0), _num(blur, "blur", 0.0, 10.0)


def _state(tool_context):
    if tool_context is None:
        raise ToolInputError("Internal error: no tool context.")
    return tool_context.state


def _label(state, label, kind):
    raw = (label or "").strip().lower().replace(" ", "_").replace("-", "_")
    if not raw:
        used = {l["label"] for l in store.get_layers(state)}
        i = 1
        while f"{kind}_{i}" in used:
            i += 1
        return f"{kind}_{i}"
    if not re.fullmatch(r"[a-z0-9_]{1,40}", raw):
        raise ToolInputError(f"label {label!r} must be 1-40 chars of letters, digits or underscores.")
    return raw


def _commit(state, label, desc, ops, at_back=False):
    """Validate (by test-render) and then add/replace the layer. All or nothing."""
    layer = {"label": label, "desc": desc, "ops": ops}
    try:
        canvas.render_layers([layer], ssaa=1)
    except Exception as e:  # noqa: BLE001
        raise ToolInputError(f"This shape could not be rendered ({type(e).__name__}: {e}). "
                             "Nothing was changed.")
    layers = store.get_layers(state)
    idx = store.find_layer(layers, label)
    if idx is None:
        if len(layers) >= config.MAX_LAYERS:
            raise ToolInputError(f"Layer limit ({config.MAX_LAYERS}) reached. "
                                 "Replace layers by re-using labels or remove some.")
        layers.insert(0, layer) if at_back else layers.append(layer)
        action = "added"
    else:
        layers[idx] = layer
        action = "replaced"
    state[store.LAYERS] = layers  # assign a new list -> recorded as a state delta
    return {"status": "ok", "action": action, "label": label, "layer_count": len(layers)}


# --------------------------------------------------------------------------- #
# Painter tools - planning
# --------------------------------------------------------------------------- #
@safe_tool
def set_plan(plan_steps: list[str], palette: list[str], key_features: list[str],
             tool_context: ToolContext = None) -> dict:
    """Record (or revise) your drawing plan and colour palette.

    Call this FIRST in the first iteration, before any drawing tool. Call it again
    later if the plan changes materially.

    Args:
        plan_steps: 5-20 ordered steps, back to front, each with concrete coordinates and
            sizes, e.g. "head: ellipse centered (100,75), rx=32, ry=29".
        palette: Colour entries written as "name=#hex", e.g. ["wall=#c9843a", "roof=#7a3b2e"].
        key_features: 3-12 short phrases naming the parts or qualities that make THIS subject instantly
            recognisable, e.g. for a house: "pitched roof", "front door", "two windows", "chimney".
            The critic checks the painting against this list.
    """
    state = _state(tool_context)
    if not isinstance(plan_steps, (list, tuple)) or not 5 <= len(plan_steps) <= 20:
        raise ToolInputError("plan_steps must be a list of 5-20 steps.")
    steps = [str(s).strip()[:240] for s in plan_steps]
    if not all(steps):
        raise ToolInputError("plan_steps must not contain empty steps.")
    if not isinstance(palette, (list, tuple)) or not 1 <= len(palette) <= 16:
        raise ToolInputError("palette must be a list of 1-16 entries like 'wall=#c9843a'.")
    pal = []
    for entry in palette:
        name, sep, value = str(entry).partition("=")
        if not sep or not name.strip():
            raise ToolInputError(f"palette entry {entry!r} must look like 'name=#hex'.")
        pal.append(f"{name.strip()}={_color(value, f'palette color for {name.strip()}')}")
    if not isinstance(key_features, (list, tuple)) or not 3 <= len(key_features) <= 12:
        raise ToolInputError("key_features must be a list of 3-12 short phrases naming what makes "
                             "the subject recognisable.")
    feats = [str(f).strip()[:80] for f in key_features]
    if not all(feats):
        raise ToolInputError("key_features must not contain empty entries.")
    state[store.PLAN] = steps
    state[store.PALETTE] = pal
    state[store.KEY_FEATURES] = feats
    return {"status": "ok", "steps": len(steps), "palette": pal, "key_features": feats,
            "next": "Now draw back to front following your plan."}


# --------------------------------------------------------------------------- #
# Painter tools - generic primitives
# --------------------------------------------------------------------------- #
@safe_tool
def set_background(top_color: str, bottom_color: str = "", tool_context: ToolContext = None) -> dict:
    """Fill the whole canvas with a flat colour or a vertical gradient. Always the back layer.

    Args:
        top_color: Colour at the top (hex or CSS name).
        bottom_color: Optional colour at the bottom; leave empty for a flat fill.
    """
    state = _state(tool_context)
    top = _color(top_color, "top_color")
    bottom = _color(bottom_color, "bottom_color", allow_empty=True)
    desc = f"background {top}" + (f" -> {bottom}" if bottom else "")
    return _commit(state, "background", desc,
                   [{"t": "bg", "top": top, "bottom": bottom}], at_back=True)


@safe_tool
def draw_ellipse(cx: float, cy: float, rx: float, ry: float, fill: str, label: str = "",
                 rotation_deg: float = 0.0, outline: str = "", outline_width: float = 0.0,
                 opacity: float = 1.0, blur: float = 0.0,
                 tool_context: ToolContext = None) -> dict:
    """Draw a filled ellipse (use rx == ry for a circle). Good for heads, bodies, wheels, suns, clouds, fruit, soft shadows.

    Canvas is 200x200, origin top-left, y grows downward. Layers stack in drawing order.
    Re-using a label replaces that layer in place.

    Args:
        cx: Centre x.
        cy: Centre y.
        rx: Horizontal radius before rotation.
        ry: Vertical radius before rotation.
        fill: Fill colour (hex or CSS name).
        label: Name for this layer, e.g. "body". Re-use it to replace the layer.
        rotation_deg: Clockwise rotation in degrees around the centre.
        outline: Optional outline colour.
        outline_width: Outline width in units (default 0.75 when an outline colour is given).
        opacity: 0.05-1.0.
        blur: Edge softness in units (0-10); use 2-6 with low opacity for soft shadows.
    """
    state = _state(tool_context)
    cx, cy = _coord(cx, "cx"), _coord(cy, "cy")
    rx, ry = _num(rx, "rx", 0.2, 400), _num(ry, "ry", 0.2, 400)
    rot = _num(rotation_deg, "rotation_deg", -720, 720)
    fill_c = _color(fill, "fill")
    stroke = _color(outline, "outline", allow_empty=True)
    sw = _num(outline_width, "outline_width", 0, 15) or (0.75 if stroke else 0.0)
    op, bl = _style(opacity, blur)
    lab = _label(state, label, "ellipse")
    desc = f"ellipse c=({cx:g},{cy:g}) r=({rx:g},{ry:g}) rot={rot:g} fill={fill_c}"
    return _commit(state, lab, desc, [{
        "t": "ellipse", "cx": cx, "cy": cy, "rx": rx, "ry": ry, "rot": rot,
        "fill": fill_c, "stroke": stroke, "sw": sw, "op": op, "blur": bl}])


@safe_tool
def draw_polygon(points: list[float], fill: str, label: str = "", smooth: bool = True,
                 outline: str = "", outline_width: float = 0.0, opacity: float = 1.0,
                 blur: float = 0.0, tool_context: ToolContext = None) -> dict:
    """Draw a filled closed shape through the given points. Good for silhouettes, hills, leaves, sails, flames, patches.

    With smooth=True the outline is a smooth spline through the points (organic shapes: use
    8-14 points). With smooth=False the corners stay sharp (angular shapes).

    Args:
        points: Flat list [x1, y1, x2, y2, ...] with at least 3 points, in order around the shape.
        fill: Fill colour.
        label: Name for this layer. Re-use it to replace the layer.
        smooth: True for a smooth organic outline, False for straight edges.
        outline: Optional outline colour.
        outline_width: Outline width in units (default 0.75 when an outline colour is given).
        opacity: 0.05-1.0.
        blur: Edge softness in units (0-10).
    """
    state = _state(tool_context)
    pts = _points(points, "points", 3)
    fill_c = _color(fill, "fill")
    stroke = _color(outline, "outline", allow_empty=True)
    sw = _num(outline_width, "outline_width", 0, 15) or (0.75 if stroke else 0.0)
    op, bl = _style(opacity, blur)
    lab = _label(state, label, "polygon")
    desc = f"polygon {len(pts)}pts first=({pts[0][0]:g},{pts[0][1]:g}) smooth={smooth} fill={fill_c}"
    return _commit(state, lab, desc, [{
        "t": "poly", "pts": pts, "smooth": bool(smooth), "round": 0.0,
        "fill": fill_c, "stroke": stroke, "sw": sw, "op": op, "blur": bl}])


@safe_tool
def draw_curve(points: list[float], color: str, width: float = 1.5, label: str = "",
               smooth: bool = True, taper: bool = False, opacity: float = 1.0,
               tool_context: ToolContext = None) -> dict:
    """Draw an open stroke through the points. Good for branches, ropes, rigging, grass blades, antennae, smoke, outlines.

    Args:
        points: Flat list [x1, y1, x2, y2, ...] with at least 2 points along the stroke.
        color: Stroke colour.
        width: Stroke width in units (0.2-20). With taper=True this is the width at the start.
        label: Name for this layer. Re-use it to replace the layer.
        smooth: Smooth spline through the points (needs 3+ points to curve).
        taper: Narrow the stroke towards its end (rope ends, grass blades, rays).
        opacity: 0.05-1.0.
    """
    state = _state(tool_context)
    pts = _points(points, "points", 2)
    col = _color(color, "color")
    w = _num(width, "width", 0.2, 20)
    op = _num(opacity, "opacity", 0.05, 1.0)
    lab = _label(state, label, "curve")
    desc = (f"curve {len(pts)}pts ({pts[0][0]:g},{pts[0][1]:g})->({pts[-1][0]:g},{pts[-1][1]:g}) "
            f"w={w:g} taper={taper} color={col}")
    return _commit(state, lab, desc, [{
        "t": "stroke", "pts": pts, "smooth": bool(smooth), "w": w,
        "taper": bool(taper), "color": col, "op": op}])


@safe_tool
def draw_rounded_rect(cx: float, cy: float, width: float, height: float, fill: str, label: str = "",
                      corner_radius: float = 0.0, rotation_deg: float = 0.0, outline: str = "",
                      outline_width: float = 0.0, opacity: float = 1.0, blur: float = 0.0,
                      tool_context: ToolContext = None) -> dict:
    """Draw a filled rectangle, optionally with rounded corners and rotated.

    Good for walls, doors, windows, boxes, signs, vehicle bodies, screens, ground strips, tree trunks.
    (cx, cy) is the CENTRE of the rectangle.

    Args:
        cx: Centre x.
        cy: Centre y.
        width: Width before rotation.
        height: Height before rotation.
        fill: Fill colour (hex or CSS name).
        label: Name for this layer. Re-use it to replace the layer.
        corner_radius: Corner rounding in units (0 = sharp corners).
        rotation_deg: Clockwise rotation in degrees around the centre.
        outline: Optional outline colour.
        outline_width: Outline width in units (default 0.75 when an outline colour is given).
        opacity: 0.05-1.0.
        blur: Edge softness in units (0-10).
    """
    state = _state(tool_context)
    cx, cy = _coord(cx, "cx"), _coord(cy, "cy")
    w, h = _num(width, "width", 0.5, 400), _num(height, "height", 0.5, 400)
    cr = _num(corner_radius, "corner_radius", 0, 200)
    rot = _num(rotation_deg, "rotation_deg", -720, 720)
    fill_c = _color(fill, "fill")
    stroke = _color(outline, "outline", allow_empty=True)
    sw = _num(outline_width, "outline_width", 0, 15) or (0.75 if stroke else 0.0)
    op, bl = _style(opacity, blur)
    lab = _label(state, label, "rect")
    corners = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
    pts = [[round(cx + px, 2), round(cy + py, 2)] for px, py in rotate_points(corners, 0, 0, rot)]
    desc = f"rect c=({cx:g},{cy:g}) size=({w:g},{h:g}) rot={rot:g} r={cr:g} fill={fill_c}"
    return _commit(state, lab, desc, [{
        "t": "poly", "pts": pts, "smooth": False, "round": cr,
        "fill": fill_c, "stroke": stroke, "sw": sw, "op": op, "blur": bl}])


@safe_tool
def draw_regular_polygon(cx: float, cy: float, radius: float, sides: int, fill: str, label: str = "",
                         star: bool = False, inner_ratio: float = 0.45, rotation_deg: float = 0.0,
                         corner_radius: float = 0.0, outline: str = "", outline_width: float = 0.0,
                         opacity: float = 1.0, blur: float = 0.0,
                         tool_context: ToolContext = None) -> dict:
    """Draw a regular polygon (triangle, pentagon, hexagon...) or a star.

    Good for roofs (sides=3), suns and flowers (star with many points), stars, gems, gears, wheels,
    pine-tree tiers. With rotation_deg=0 the first vertex points straight up.

    Args:
        cx: Centre x.
        cy: Centre y.
        radius: Distance from the centre to the (outer) vertices.
        sides: Number of sides (3-16), or number of star points when star is true.
        fill: Fill colour.
        label: Name for this layer. Re-use it to replace the layer.
        star: True for a star (alternating outer and inner vertices).
        inner_ratio: For stars, inner radius / outer radius (0.1-0.95); small = spiky.
        rotation_deg: Clockwise rotation in degrees around the centre.
        corner_radius: Corner rounding in units (0 = sharp).
        outline: Optional outline colour.
        outline_width: Outline width in units (default 0.75 when an outline colour is given).
        opacity: 0.05-1.0.
        blur: Edge softness in units (0-10).
    """
    state = _state(tool_context)
    cx, cy = _coord(cx, "cx"), _coord(cy, "cy")
    R = _num(radius, "radius", 0.5, 400)
    n = int(_num(sides, "sides", 3, 16))
    ratio = _num(inner_ratio, "inner_ratio", 0.1, 0.95)
    rot = _num(rotation_deg, "rotation_deg", -720, 720)
    cr = _num(corner_radius, "corner_radius", 0, 100)
    fill_c = _color(fill, "fill")
    stroke = _color(outline, "outline", allow_empty=True)
    sw = _num(outline_width, "outline_width", 0, 15) or (0.75 if stroke else 0.0)
    op, bl = _style(opacity, blur)
    lab = _label(state, label, "polygon")
    local = []
    if star:
        for i in range(2 * n):
            r = R if i % 2 == 0 else R * ratio
            a = math.radians(-90 + i * 180.0 / n)
            local.append((r * math.cos(a), r * math.sin(a)))
    else:
        for i in range(n):
            a = math.radians(-90 + i * 360.0 / n)
            local.append((R * math.cos(a), R * math.sin(a)))
    pts = [[round(cx + px, 2), round(cy + py, 2)] for px, py in rotate_points(local, 0, 0, rot)]
    kind = f"{n}-point star" if star else f"{n}-gon"
    desc = f"{kind} c=({cx:g},{cy:g}) R={R:g} rot={rot:g} fill={fill_c}"
    return _commit(state, lab, desc, [{
        "t": "poly", "pts": pts, "smooth": False, "round": cr,
        "fill": fill_c, "stroke": stroke, "sw": sw, "op": op, "blur": bl}])


# --------------------------------------------------------------------------- #
# Painter tools - patterns
# --------------------------------------------------------------------------- #
@safe_tool
def draw_stripes(cx: float, cy: float, rx: float, ry: float, color: str, label: str = "",
                 count: int = 6, stripe_width: float = 2.5, length_ratio: float = 0.5,
                 direction: str = "vertical", rotation_deg: float = 0.0, opacity: float = 0.8,
                 tool_context: ToolContext = None) -> dict:
    """Add parallel tapered stripes inside an elliptical region (clipped to it).

    Good for zebra or tiger stripes, wood grain, hatching/shading, rays, feather or leaf markings.
    Use it AFTER the shape it decorates, with the same cx, cy, rx, ry, rotation_deg as that shape's
    ellipse. Stripes are clipped to this ELLIPSE, not to the shape's outline, so pick a region that lies
    fully inside the shape; otherwise stripes spill onto the background (for curved or irregular
    shapes use draw_curve strokes instead).

    Args:
        cx: Region centre x.
        cy: Region centre y.
        rx: Region horizontal radius.
        ry: Region vertical radius.
        color: Stripe colour (usually a darker shade of the surface).
        label: Name for this layer, e.g. "wing_stripes".
        count: Number of stripes (2-16).
        stripe_width: Stripe width at the root, in units (typically 2-4).
        length_ratio: How far each stripe reaches across the region (0.1-1.0).
        direction: "vertical" (stripes start at the top edge, run down) or "horizontal"
            (start at the left edge, run right).
        rotation_deg: Clockwise rotation of the region/stripes about the centre.
        opacity: 0.05-1.0.
    """
    state = _state(tool_context)
    cx, cy = _coord(cx, "cx"), _coord(cy, "cy")
    rx, ry = _num(rx, "rx", 1, 400), _num(ry, "ry", 1, 400)
    col = _color(color, "color")
    cnt = int(_num(count, "count", 2, 16))
    sw = _num(stripe_width, "stripe_width", 0.3, 20)
    lr = _num(length_ratio, "length_ratio", 0.1, 1.0)
    rot = _num(rotation_deg, "rotation_deg", -720, 720)
    op = _num(opacity, "opacity", 0.05, 1.0)
    if direction not in ("vertical", "horizontal"):
        raise ToolInputError("direction must be 'vertical' or 'horizontal'.")
    lab = _label(state, label, "stripes")

    children = []
    for i in range(cnt):
        vary = 0.85 + 0.3 * ((i * 37) % 10) / 10
        if direction == "vertical":
            xi = -rx + (i + 0.5) * (2 * rx / cnt)
            length = 2 * ry * lr * vary
            shift = -(xi / rx) * rx * 0.08
            local = [(xi, -ry * 1.02), (xi + shift * 0.5, -ry * 1.02 + length * 0.5),
                     (xi + shift, -ry * 1.02 + length)]
        else:
            yi = -ry + (i + 0.5) * (2 * ry / cnt)
            length = 2 * rx * lr * vary
            shift = -(yi / ry) * ry * 0.08
            local = [(-rx * 1.02, yi), (-rx * 1.02 + length * 0.5, yi + shift * 0.5),
                     (-rx * 1.02 + length, yi + shift)]
        pts = [[round(cx + px, 2), round(cy + py, 2)] for px, py in rotate_points(local, 0, 0, rot)]
        children.append({"t": "stroke", "pts": pts, "smooth": True, "w": sw,
                         "taper": True, "color": col, "op": op})
    ops = [{"t": "clip", "clip": {"t": "ellipse", "cx": cx, "cy": cy, "rx": rx, "ry": ry, "rot": rot},
            "children": children}]
    desc = f"stripes in ellipse c=({cx:g},{cy:g}) r=({rx:g},{ry:g}) count={cnt} {direction} color={col}"
    return _commit(state, lab, desc, ops)


# --------------------------------------------------------------------------- #
# Painter tools - editing the canvas
# --------------------------------------------------------------------------- #
@safe_tool
def remove_layer(label: str, tool_context: ToolContext = None) -> dict:
    """Delete one layer by its label.

    Args:
        label: The layer label as listed under "Layers currently on the canvas".
    """
    state = _state(tool_context)
    layers = store.get_layers(state)
    idx = store.find_layer(layers, _label(state, label, "x") if label else "")
    if idx is None:
        raise ToolInputError(f"No layer named {label!r}. Existing: {[l['label'] for l in layers]}")
    removed = layers.pop(idx)
    state[store.LAYERS] = layers
    return {"status": "ok", "removed": removed["label"], "layer_count": len(layers)}


@safe_tool
def reorder_layer(label: str, position: str, tool_context: ToolContext = None) -> dict:
    """Change a layer's stacking order.

    Args:
        label: Layer label.
        position: "front" (top), "back" (bottom, just above the background), "forward" or "backward" (one step).
    """
    state = _state(tool_context)
    if position not in ("front", "back", "forward", "backward"):
        raise ToolInputError("position must be 'front', 'back', 'forward' or 'backward'.")
    layers = store.get_layers(state)
    idx = store.find_layer(layers, label.strip().lower() if label else "")
    if idx is None:
        raise ToolInputError(f"No layer named {label!r}. Existing: {[l['label'] for l in layers]}")
    layer = layers.pop(idx)
    has_bg = bool(layers) and layers[0]["label"] == "background"
    floor = 1 if has_bg else 0
    new = {"front": len(layers), "back": floor,
           "forward": min(len(layers), idx + 1), "backward": max(floor, idx - 1)}[position]
    layers.insert(new, layer)
    state[store.LAYERS] = layers
    return {"status": "ok", "label": layer["label"], "new_index": new}


@safe_tool
def clear_canvas(tool_context: ToolContext = None) -> dict:
    """Remove every layer and start over. Use only if the painting is beyond repair."""
    state = _state(tool_context)
    state[store.LAYERS] = []
    return {"status": "ok", "layer_count": 0}


@safe_tool
def revert_iteration(tool_context: ToolContext = None) -> dict:
    """Undo everything drawn in THIS iteration and return to the previous painting."""
    state = _state(tool_context)
    state[store.LAYERS] = list(state.get(store.LAYERS_CHECKPOINT) or [])
    return {"status": "ok", "layer_count": len(state[store.LAYERS])}


# --------------------------------------------------------------------------- #
# Critic tool
# --------------------------------------------------------------------------- #
@safe_tool
def submit_critique(score: int, satisfied: bool, summary: str, strengths: list[str],
                    improvements: list[str], tool_context: ToolContext = None) -> dict:
    """Submit your review of the current painting. Call exactly once; this ends your turn.

    If satisfied is true (and score >= 8) the painting loop STOPS. Otherwise the painter
    receives your improvements and revises the painting.

    Args:
        score: Overall quality 1-10 (8+ = a clearly well-drawn subject with only minor polish left).
        satisfied: True only if the painting is good enough to stop.
        summary: One or two sentences on the overall impression.
        strengths: 1-4 specific things that work and should be kept.
        improvements: 0-5 concrete, actionable fixes in priority order. Refer to layer labels and
            canvas coordinates, e.g. "right_eye is too low: move from (118,82) to (118,76)".
            Required (at least 1) when satisfied is false.
    """
    state = _state(tool_context)
    try:
        score_i = int(score)
    except (TypeError, ValueError):
        raise ToolInputError("score must be an integer 1-10.")
    if not 1 <= score_i <= 10:
        raise ToolInputError("score must be between 1 and 10.")
    clean = lambda xs, n: [str(x).strip()[:400] for x in (xs or []) if str(x).strip()][:n]  # noqa: E731
    strengths_c, improve_c = clean(strengths, 4), clean(improvements, 5)
    summary_c = str(summary or "").strip()[:500]
    if not summary_c:
        raise ToolInputError("summary must not be empty.")
    if not satisfied and not improve_c:
        raise ToolInputError("When satisfied is false you must list at least one improvement.")

    approved, note = bool(satisfied), ""
    if approved and score_i < config.APPROVAL_SCORE:
        approved, note = False, f"Approval ignored: score {score_i} < {config.APPROVAL_SCORE}."
        if not improve_c:
            improve_c = ["Raise overall quality: refine proportions and detail until it scores 8+."]
    if approved and not store.get_layers(state):
        approved, note = False, "Approval ignored: the canvas is empty."
        improve_c = improve_c or ["The canvas is empty: draw the subject."]

    critique = {"iteration": int(state.get(store.ITERATION, 0)), "score": score_i, "satisfied": approved,
                "summary": summary_c, "strengths": strengths_c, "improvements": improve_c}
    state[store.CRITIQUE] = critique
    state[store.CRITIC_FEEDBACK] = store.format_critique(critique)
    if approved:
        tool_context.actions.escalate = True       # LoopAgent stops after this turn
    tool_context.actions.skip_summarization = True  # no extra LLM call needed after this tool
    return {"status": "ok", "approved": approved, "score": score_i, "note": note}


DRAWING_TOOLS = [set_background, draw_ellipse, draw_polygon, draw_curve, draw_rounded_rect,
                 draw_regular_polygon, draw_stripes]
EDIT_TOOLS = [remove_layer, reorder_layer, clear_canvas, revert_iteration]

PAINTER_TOOLS = [set_plan] + DRAWING_TOOLS + EDIT_TOOLS
CRITIC_TOOLS = [submit_critique]
DRAWING_TOOL_NAMES = frozenset(t.__name__ for t in DRAWING_TOOLS)
