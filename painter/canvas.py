"""Deterministic canvas renderer (Pillow only).

The painting is *not* stored as pixels. It is stored as a list of "layers",
each holding primitive ops, in the ADK session state. Rendering replays the
layers, so the canvas is JSON-serialisable, individual layers can be replaced
or removed, and a bad change can be rolled back.

Primitive ops (all coordinates are logical units, 0..CANVAS_SIZE, y down):

    {"t": "bg",      "top": "#hex", "bottom": "#hex" | None}
    {"t": "ellipse", "cx","cy","rx","ry","rot", "fill","stroke","sw","op","blur"}
    {"t": "poly",    "pts": [[x,y],...], "smooth": bool, "round": float,
                     "fill","stroke","sw","op","blur"}
    {"t": "stroke",  "pts": [[x,y],...], "smooth": bool, "w": float,
                     "taper": bool, "color": "#hex", "op": float}
    {"t": "clip",    "clip": <ellipse|poly op>, "children": [<ops>]}
"""
from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path

from PIL import Image, ImageColor, ImageDraw, ImageFilter, ImageFont

from . import config

SIZE = config.CANVAS_SIZE
PAPER = "#fbf9f3"


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def rotate_point(p, cx, cy, deg):
    a = math.radians(deg)
    ca, sa = math.cos(a), math.sin(a)
    x, y = p[0] - cx, p[1] - cy
    return (cx + x * ca - y * sa, cy + x * sa + y * ca)


def rotate_points(pts, cx, cy, deg):
    return [rotate_point(p, cx, cy, deg) for p in pts]


def ellipse_points(cx, cy, rx, ry, rot_deg=0.0, n=96):
    pts = []
    for i in range(n):
        t = 2 * math.pi * i / n
        pts.append((cx + rx * math.cos(t), cy + ry * math.sin(t)))
    return rotate_points(pts, cx, cy, rot_deg) if rot_deg else pts


def catmull_rom(points, closed, samples=14):
    """Uniform Catmull-Rom spline through `points`."""
    pts = [tuple(p) for p in points]
    n = len(pts)
    if n < 3:
        return pts
    out = []
    segs = n if closed else n - 1
    for i in range(segs):
        if closed:
            p0, p1, p2, p3 = pts[(i - 1) % n], pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
        else:
            p0, p1, p2, p3 = pts[max(i - 1, 0)], pts[i], pts[i + 1], pts[min(i + 2, n - 1)]
        for k in range(samples):
            t = k / samples
            t2, t3 = t * t, t * t * t
            out.append(tuple(
                0.5 * (2 * p1[j]
                       + (-p0[j] + p2[j]) * t
                       + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * t2
                       + (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * t3)
                for j in (0, 1)))
    if not closed:
        out.append(pts[-1])
    return out


def rounded_polygon(points, radius, samples=6):
    """Polygon with each corner replaced by a quadratic Bezier of ~`radius`."""
    pts = [tuple(p) for p in points]
    n = len(pts)
    out = []
    for i in range(n):
        prev, cur, nxt = pts[i - 1], pts[i], pts[(i + 1) % n]
        ax, ay = prev[0] - cur[0], prev[1] - cur[1]
        bx, by = nxt[0] - cur[0], nxt[1] - cur[1]
        la, lb = math.hypot(ax, ay), math.hypot(bx, by)
        if la < 1e-6 or lb < 1e-6:
            out.append(cur)
            continue
        r = min(radius, la / 2, lb / 2)
        p_in = (cur[0] + ax / la * r, cur[1] + ay / la * r)
        p_out = (cur[0] + bx / lb * r, cur[1] + by / lb * r)
        for k in range(samples + 1):
            t = k / samples
            u = 1 - t
            out.append((u * u * p_in[0] + 2 * u * t * cur[0] + t * t * p_out[0],
                        u * u * p_in[1] + 2 * u * t * cur[1] + t * t * p_out[1]))
    return out


def shape_points(op):
    """Outline of an ellipse/poly op in logical coordinates."""
    t = op["t"]
    if t == "ellipse":
        return ellipse_points(op["cx"], op["cy"], op["rx"], op["ry"], op.get("rot", 0.0))
    if t == "poly":
        pts = [tuple(p) for p in op["pts"]]
        if op.get("round", 0) > 0:
            return rounded_polygon(pts, op["round"])
        if op.get("smooth"):
            return catmull_rom(pts, True)
        return pts
    raise ValueError(f"not a shape op: {t!r}")


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
class _Surface:
    """An RGB image plus the offset/scale needed to map logical coords to pixels."""

    def __init__(self, img, s, ox=0, oy=0):
        self.img, self.s, self.ox, self.oy = img, s, ox, oy

    def px(self, pts):
        return [(x * self.s - self.ox, y * self.s - self.oy) for x, y in pts]


def _bbox(pix_pts, margin=0.0):
    xs = [p[0] for p in pix_pts]
    ys = [p[1] for p in pix_pts]
    return (min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin)


def _paint(surf, bbox, draw_fn, color, opacity=1.0, blur=0.0):
    """Paint `color` through a mask drawn by draw_fn(draw, dx, dy).

    The mask only covers the shape's bounding box, which keeps replay fast.
    """
    W, H = surf.img.size
    pad = 2 + int(3 * blur * surf.s)
    x0 = max(0, int(math.floor(bbox[0])) - pad)
    y0 = max(0, int(math.floor(bbox[1])) - pad)
    x1 = min(W, int(math.ceil(bbox[2])) + pad)
    y1 = min(H, int(math.ceil(bbox[3])) + pad)
    if x1 <= x0 or y1 <= y0:
        return
    mask = Image.new("L", (x1 - x0, y1 - y0), 0)
    draw_fn(ImageDraw.Draw(mask), -x0, -y0)
    if blur > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(blur * surf.s))
    if opacity < 1.0:
        mask = mask.point(lambda v: int(v * opacity))
    surf.img.paste(ImageColor.getrgb(color)[:3], (x0, y0, x1, y1), mask)


def _draw_bg(surf, op):
    W, H = surf.img.size
    top = ImageColor.getrgb(op["top"])[:3]
    if not op.get("bottom"):
        surf.img.paste(top, (0, 0, W, H))
        return
    bottom = ImageColor.getrgb(op["bottom"])[:3]
    grad = Image.linear_gradient("L").resize((W, H), Image.BILINEAR)
    surf.img.paste(Image.composite(Image.new("RGB", (W, H), bottom),
                                   Image.new("RGB", (W, H), top), grad))


def _draw_shape(surf, op):
    pts = surf.px(shape_points(op))
    if len(pts) < 3:
        return
    opacity, blur = op.get("op", 1.0), op.get("blur", 0.0)
    if op.get("fill"):
        _paint(surf, _bbox(pts),
               lambda d, dx, dy: d.polygon([(x + dx, y + dy) for x, y in pts], fill=255),
               op["fill"], opacity, blur)
    if op.get("stroke") and op.get("sw", 0) > 0:
        w = max(1, round(op["sw"] * surf.s))
        ring = pts + [pts[0]]
        _paint(surf, _bbox(pts, w),
               lambda d, dx, dy: d.line([(x + dx, y + dy) for x, y in ring],
                                        fill=255, width=w, joint="curve"),
               op["stroke"], opacity, blur)


def _resample(pix, step):
    """Walk a polyline and emit a point every `step` pixels (plus the end)."""
    out = [pix[0]]
    carry = 0.0
    for a, b in zip(pix, pix[1:]):
        seg = math.hypot(b[0] - a[0], b[1] - a[1])
        if seg < 1e-9:
            continue
        pos = step - carry
        while pos <= seg:
            t = pos / seg
            out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
            pos += step
        carry = seg - (pos - step)
    if out[-1] != pix[-1]:
        out.append(pix[-1])
    return out


def _draw_stroke(surf, op):
    pts = [tuple(p) for p in op["pts"]]
    if op.get("smooth", True) and len(pts) >= 3:
        pts = catmull_rom(pts, False)
    pix = surf.px(pts)
    width = op["w"] * surf.s
    opacity = op.get("op", 1.0)

    if op.get("taper"):
        path = _resample(pix, max(1.0, width * 0.12))
        r0, r1 = width / 2, max(0.5, width * 0.06)
        last = max(1, len(path) - 1)
        radii = [r0 + (r1 - r0) * i / last for i in range(len(path))]

        def draw(d, dx, dy):
            for (x, y), r in zip(path, radii):
                d.ellipse([x + dx - r, y + dy - r, x + dx + r, y + dy + r], fill=255)
    else:
        w = max(1, round(width))
        r = w / 2

        def draw(d, dx, dy):
            d.line([(x + dx, y + dy) for x, y in pix], fill=255, width=w, joint="curve")
            for x, y in (pix[0], pix[-1]):
                d.ellipse([x + dx - r, y + dy - r, x + dx + r, y + dy + r], fill=255)

    _paint(surf, _bbox(pix, width / 2 + 2), draw, op["color"], opacity)


def _draw_clip(surf, op):
    pts = surf.px(shape_points(op["clip"]))
    if len(pts) < 3:
        return
    W, H = surf.img.size
    bb = _bbox(pts, 2)
    x0, y0 = max(0, int(math.floor(bb[0]))), max(0, int(math.floor(bb[1])))
    x1, y1 = min(W, int(math.ceil(bb[2]))), min(H, int(math.ceil(bb[3])))
    if x1 <= x0 or y1 <= y0:
        return
    region = surf.img.crop((x0, y0, x1, y1))
    sub = _Surface(region, surf.s, surf.ox + x0, surf.oy + y0)
    for child in op["children"]:
        _draw_op(sub, child)
    mask = Image.new("L", region.size, 0)
    ImageDraw.Draw(mask).polygon([(x - x0, y - y0) for x, y in pts], fill=255)
    surf.img.paste(region, (x0, y0), mask)


def _draw_op(surf, op):
    t = op["t"]
    if t == "bg":
        _draw_bg(surf, op)
    elif t in ("ellipse", "poly"):
        _draw_shape(surf, op)
    elif t == "stroke":
        _draw_stroke(surf, op)
    elif t == "clip":
        _draw_clip(surf, op)
    else:
        raise ValueError(f"unknown op type {t!r}")


def render_layers(layers, ssaa=None):
    """Replay `layers` onto a fresh canvas and return an RGB PIL image."""
    s = ssaa or config.SSAA
    img = Image.new("RGB", (SIZE * s, SIZE * s), ImageColor.getrgb(PAPER))
    surf = _Surface(img, s)
    for layer in layers:
        for op in layer["ops"]:
            _draw_op(surf, op)
    if s != 1:
        img = img.resize((SIZE, SIZE), Image.BOX)  # area average: exact for integer SSAA, no ringing
    return img


# --------------------------------------------------------------------------- #
# Views for the agents (overlays are NOT part of the saved painting)
# --------------------------------------------------------------------------- #
def _font(size=13):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def _upscale(img):
    k = config.VIEW_SCALE
    return img.convert("RGB").resize((img.width * k, img.height * k), Image.BILINEAR)


def add_grid(img, step=None):
    """Upscaled copy with a faint coordinate grid + labels (canvas units), for the painter."""
    step, k = step or config.GRID_STEP, config.VIEW_SCALE
    base = _upscale(img)
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    font = _font(14)
    v = 0
    while v <= SIZE:
        major = v % step == 0
        color = (40, 90, 200, 100 if major else 45)
        d.line([(v * k, 0), (v * k, SIZE * k)], fill=color, width=1)
        d.line([(0, v * k), (SIZE * k, v * k)], fill=color, width=1)
        if major and v < SIZE:
            d.text((v * k + 3, 2), str(v), font=font, fill=(20, 50, 160, 255))
            d.text((3, v * k + 2), str(v), font=font, fill=(20, 50, 160, 255))
        v += step // 2
    return Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")


def add_rulers(img, step=None):
    """Upscaled copy with tick marks + labels on the edges only (canvas units), for the critic."""
    step, k = step or config.GRID_STEP, config.VIEW_SCALE
    out = _upscale(img)
    d = ImageDraw.Draw(out)
    font = _font(14)
    W = SIZE * k
    v = 0
    while v <= SIZE:
        long = v % step == 0
        n = 14 if long else 7
        p = v * k
        for a, b in (((p, 0), (p, n)), ((p, W - 1), (p, W - 1 - n)),
                     ((0, p), (n, p)), ((W - 1, p), (W - 1 - n, p))):
            d.line([a, b], fill=(60, 60, 60), width=1)
        if long and 0 < v < SIZE:
            d.text((p + 2, 15), str(v), font=font, fill=(40, 40, 40), stroke_width=2, stroke_fill=(255, 255, 255))
            d.text((16, p - 7), str(v), font=font, fill=(40, 40, 40), stroke_width=2, stroke_fill=(255, 255, 255))
        v += step // 2
    return out


def to_png_bytes(img):
    import io
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def save_png_atomic(img, path):
    """Write the PNG to a temp file, then rename, so readers never see a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".png", dir=path.parent)
    os.close(fd)
    try:
        img.save(tmp, "PNG")
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def load_png(path):
    """Load and validate a saved painting; raises if unreadable or wrong size."""
    with Image.open(path) as im:
        im.load()
        out = im.convert("RGB")
    if out.size != (SIZE, SIZE):
        raise ValueError(f"{path} is {out.size}, expected {(SIZE, SIZE)}")
    return out
