"""Subject-agnostic behaviour: prompts, key features, and the generic shape tools."""
import math

import pytest

from painter import canvas, prompts, store
from painter import tools as T


class Ctx:
    def __init__(self, state):
        self.state = state


def labels(ctx):
    return [l["label"] for l in store.get_layers(ctx.state)]











def test_improvement_prompt_lists_key_features():
    s = {store.SUBJECT: "a barn", store.ITERATION: 2, store.PLAN: ["roof"], store.KEY_FEATURES: ["hay loft"]}
    assert "hay loft" in prompts.painter_instruction(Ctx(s))


def test_reset_clears_key_features():
    s = {store.KEY_FEATURES: ["x"]}
    store.reset_run_state(s, "a barn")
    assert s[store.KEY_FEATURES] == []


# ---- generic tools ---- #
def test_rounded_rect_geometry_and_rotation(ctx):
    assert T.draw_rounded_rect(100, 100, 60, 30, "#ff0000", label="door", tool_context=ctx)["status"] == "ok"
    img = canvas.render_layers(store.get_layers(ctx.state))
    assert img.getpixel((100, 100)) == (255, 0, 0) and img.getpixel((75, 100)) == (255, 0, 0)
    assert img.getpixel((100, 80)) != (255, 0, 0)          # outside the 30-high rectangle
    T.draw_rounded_rect(100, 100, 60, 30, "#ff0000", label="door", rotation_deg=90, tool_context=ctx)
    img = canvas.render_layers(store.get_layers(ctx.state))
    assert img.getpixel((100, 75)) == (255, 0, 0) and img.getpixel((75, 100)) != (255, 0, 0)


def test_rounded_rect_corner_radius_cuts_the_corner(ctx):
    T.draw_rounded_rect(100, 100, 80, 80, "#ff0000", label="sharp", tool_context=ctx)
    sharp = canvas.render_layers(store.get_layers(ctx.state))
    T.draw_rounded_rect(100, 100, 80, 80, "#ff0000", label="sharp", corner_radius=20, tool_context=ctx)
    round_ = canvas.render_layers(store.get_layers(ctx.state))
    assert sharp.getpixel((62, 62)) == (255, 0, 0) and round_.getpixel((62, 62)) != (255, 0, 0)
    assert round_.getpixel((100, 100)) == (255, 0, 0)


def test_regular_polygon_triangle_points_up(ctx):
    assert T.draw_regular_polygon(100, 100, 40, 3, "#00ff00", label="roof", tool_context=ctx)["status"] == "ok"
    pts = store.get_layers(ctx.state)[0]["ops"][0]["pts"]
    assert len(pts) == 3 and min(p[1] for p in pts) == pytest.approx(60, abs=0.1)   # apex at cy - R
    img = canvas.render_layers(store.get_layers(ctx.state))
    assert img.getpixel((100, 110)) == (0, 255, 0) and img.getpixel((100, 62)) != (255, 255, 255)


def test_star_has_alternating_radii(ctx):
    T.draw_regular_polygon(100, 100, 40, 5, "yellow", label="s", star=True, inner_ratio=0.5, tool_context=ctx)
    pts = store.get_layers(ctx.state)[0]["ops"][0]["pts"]
    radii = [math.hypot(x - 100, y - 100) for x, y in pts]
    assert len(pts) == 10
    assert radii[0::2] == pytest.approx([40] * 5, abs=0.2) and radii[1::2] == pytest.approx([20] * 5, abs=0.2)


@pytest.mark.parametrize("kwargs", [dict(sides=2), dict(sides=17), dict(radius=0), dict(inner_ratio=0.99),
                                    dict(fill="nope"), dict(sides="x")])
def test_regular_polygon_rejects_bad_args(ctx, kwargs):
    args = dict(cx=100, cy=100, radius=30, sides=5, fill="red", label="p")
    args.update(kwargs)
    r = T.draw_regular_polygon(**args, tool_context=ctx)
    assert r["status"] == "error" and labels(ctx) == []


@pytest.mark.parametrize("kwargs", [dict(width=0), dict(height=-3), dict(corner_radius=-1), dict(fill="")])
def test_rounded_rect_rejects_bad_args(ctx, kwargs):
    args = dict(cx=100, cy=100, width=40, height=30, fill="red", label="r")
    args.update(kwargs)
    assert T.draw_rounded_rect(**args, tool_context=ctx)["status"] == "error" and labels(ctx) == []


def test_a_scene_can_be_painted_with_generic_tools(ctx):
    """A little house: the generic tools alone are enough to paint a recognisable scene."""
    steps = [
        lambda: T.set_plan(list("abcde"), ["wall=#c0504d"], ["walls", "roof", "door"], tool_context=ctx),
        lambda: T.set_background("#bfe3ff", "#eaf6ff", tool_context=ctx),
        lambda: T.draw_rounded_rect(100, 190, 260, 40, "#7bb661", label="grass", tool_context=ctx),
        lambda: T.draw_rounded_rect(100, 135, 80, 55, "#c0504d", label="walls", tool_context=ctx),
        lambda: T.draw_regular_polygon(100, 100, 52, 3, "#6b3a2a", label="roof", tool_context=ctx),
        lambda: T.draw_rounded_rect(100, 152, 16, 26, "#4a2c1d", label="door", corner_radius=3, tool_context=ctx),
        lambda: T.draw_regular_polygon(158, 40, 14, 8, "#ffd23f", label="sun", star=True, tool_context=ctx),
    ]
    assert all(s()["status"] == "ok" for s in steps)
    img = canvas.render_layers(store.get_layers(ctx.state))
    assert img.getpixel((100, 135)) == (192, 80, 77)          # wall
    assert img.getpixel((100, 160)) == (74, 44, 29)           # door


# ---- the package contains nothing subject-specific ---- #
def test_prompts_are_identical_for_every_subject_except_the_subject_text():
    a, b = "a sailboat at sunset", "a tabby cat on a sofa"
    for fn in (prompts.painter_instruction, prompts.critic_instruction):
        pa = fn(Ctx({store.SUBJECT: a, store.ITERATION: 1})).replace(a, "X")
        pb = fn(Ctx({store.SUBJECT: b, store.ITERATION: 1})).replace(b, "X")
        assert pa == pb and "GENERAL METHOD" in prompts.painter_instruction(Ctx({store.SUBJECT: a}))


def test_critic_rubric_is_generic_and_uses_key_features():
    s = {store.SUBJECT: "a red barn", store.ITERATION: 2, store.KEY_FEATURES: ["gambrel roof", "big doors"]}
    text = prompts.critic_instruction(Ctx(s))
    assert "gambrel roof" in text and "big doors" in text and "Judge against THIS subject" in text
    assert "key_features" in prompts.painter_instruction(Ctx({store.SUBJECT: "x", store.ITERATION: 1}))


def test_no_animal_specific_code_or_prompts_in_the_package():
    import re
    from pathlib import Path
    forbidden = re.compile(r"\b(cats?|kittens?|tabby|whiskers?|felines?)\b|draw_cat|_cat_|is_cat", re.I)
    pkg = Path(prompts.__file__).parent
    hits = [(p.name, m.group(0)) for p in pkg.glob("*.py") for m in forbidden.finditer(p.read_text())]
    assert hits == []
    assert not any("cat" in t.__name__ for t in T.PAINTER_TOOLS + T.CRITIC_TOOLS)
