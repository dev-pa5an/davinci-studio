import inspect
import math

import pytest

from painter import canvas, config, store
from painter import tools as T
import scripted_scene
import stubs


def labels(ctx):
    return [l["label"] for l in store.get_layers(ctx.state)]


def ok(r):
    assert r["status"] == "ok", r
    return r


def err(r):
    assert r["status"] == "error" and r["message"], r
    return r


# ---- schema friendliness (ADK builds the function declaration from these) ---- #
ALLOWED = {float, int, str, bool, list[float], list[str]}


@pytest.mark.parametrize("fn", T.PAINTER_TOOLS + T.CRITIC_TOOLS, ids=lambda f: f.__name__)
def test_tool_signatures_are_adk_friendly(fn):
    sig = inspect.signature(fn)
    assert "tool_context" in sig.parameters and sig.parameters["tool_context"].default is None
    for name, p in sig.parameters.items():
        if name != "tool_context":
            assert p.annotation in ALLOWED, f"{fn.__name__}.{name}: {p.annotation}"
    doc = inspect.getdoc(fn)
    assert doc and (not [n for n in sig.parameters if n != "tool_context"] or "Args:" in doc)
    assert fn.__name__ == fn.__wrapped__.__name__


# ---- plan ---- #
def test_set_plan_stores_plan_and_normalises_palette(ctx):
    r = ok(T.set_plan(list("abcde"), ["wall=orange", "roof = #FFF"], ["walls", "roof", "door"], tool_context=ctx))
    assert ctx.state[store.PLAN] == list("abcde")
    assert ctx.state[store.KEY_FEATURES] == ["walls", "roof", "door"]
    assert ctx.state[store.PALETTE] == ["wall=#ffa500", "roof=#ffffff"]
    assert r["steps"] == 5


@pytest.mark.parametrize("steps,pal,feats", [
    (["a"], ["x=#fff"], list("xyz")), (list("abcde"), [], list("xyz")), (list("abcde"), ["nocolor"], list("xyz")),
    (list("abcde"), ["x=notacolor"], list("xyz")), (list("abcd") + [""], ["x=red"], list("xyz")),
    (list("abcde"), ["x=red"], ["only", "two"]), (list("abcde"), ["x=red"], ["a", "", "c"]),
    (list("abcde"), ["x=red"], list("abcdefghijklm")), (list("abcde"), ["x=red"], "not a list"),
])
def test_set_plan_rejects_bad_input(ctx, steps, pal, feats):
    err(T.set_plan(steps, pal, feats, tool_context=ctx))
    assert not ctx.state.get(store.PLAN)


# ---- primitives ---- #
def test_draw_ellipse_adds_layer_with_description(ctx):
    ok(T.draw_ellipse(100, 75, 25, 20, "#c98a45", label="Head", tool_context=ctx))
    (layer,) = store.get_layers(ctx.state)
    assert layer["label"] == "head" and "ellipse" in layer["desc"] and "#c98a45" in layer["desc"]


def test_same_label_replaces_in_place_and_keeps_z_order(ctx):
    for lab in ("a", "b", "c"):
        ok(T.draw_ellipse(100, 100, 10, 10, "red", label=lab, tool_context=ctx))
    r = ok(T.draw_ellipse(50, 50, 8, 8, "blue", label="b", tool_context=ctx))
    assert r["action"] == "replaced" and labels(ctx) == ["a", "b", "c"]
    assert store.get_layers(ctx.state)[1]["ops"][0]["cx"] == 50


def test_auto_labels_are_unique(ctx):
    for _ in range(3):
        ok(T.draw_ellipse(100, 100, 10, 10, "red", tool_context=ctx))
    assert labels(ctx) == ["ellipse_1", "ellipse_2", "ellipse_3"]


@pytest.mark.parametrize("kwargs", [
    dict(fill="not-a-color"), dict(fill=""), dict(rx=-5), dict(rx=float("nan")), dict(cx=1e9),
    dict(cy="abc"), dict(opacity=0), dict(opacity=3), dict(blur=999), dict(label="bad label!"),
    dict(outline="nope"),
])
def test_bad_ellipse_args_error_and_change_nothing(ctx, kwargs):
    args = dict(cx=100, cy=75, rx=12, ry=12, fill="red", label="x")
    args.update(kwargs)
    err(T.draw_ellipse(**args, tool_context=ctx))
    assert store.get_layers(ctx.state) == []


def test_outline_defaults_width(ctx):
    ok(T.draw_ellipse(100, 75, 12, 12, "red", outline="black", label="o", tool_context=ctx))
    assert store.get_layers(ctx.state)[0]["ops"][0]["sw"] == 0.75


def test_polygon_and_curve_validation(ctx):
    ok(T.draw_polygon([25, 25, 50, 25, 37, 50], "red", label="tri", smooth=False, tool_context=ctx))
    ok(T.draw_curve([25, 25, 50, 37, 75, 25], "black", width=1, taper=True, tool_context=ctx))
    err(T.draw_polygon([25, 25, 50, 25, 37], "red", tool_context=ctx))          # odd count
    err(T.draw_polygon([25, 25, 50, 25], "red", tool_context=ctx))               # < 3 points
    err(T.draw_curve([25, 25], "black", tool_context=ctx))                         # < 2 points
    err(T.draw_curve([0.0] * (2 * config.MAX_POINTS + 2), "black", tool_context=ctx))  # too many
    err(T.draw_curve("25,25,50,50", "black", tool_context=ctx))                  # not a list
    assert len(labels(ctx)) == 2


def test_background_is_always_at_the_back_and_replaced_not_duplicated(ctx):
    ok(T.draw_ellipse(100, 100, 10, 10, "red", label="a", tool_context=ctx))
    ok(T.set_background("#000", "#fff", tool_context=ctx))
    ok(T.set_background("blue", tool_context=ctx))
    assert labels(ctx) == ["background", "a"]


def test_layer_cap(ctx, monkeypatch):
    monkeypatch.setattr(config, "MAX_LAYERS", 2)
    ok(T.draw_ellipse(1, 1, 5, 5, "red", label="a", tool_context=ctx))
    ok(T.draw_ellipse(1, 1, 5, 5, "red", label="b", tool_context=ctx))
    err(T.draw_ellipse(1, 1, 5, 5, "red", label="c", tool_context=ctx))
    ok(T.draw_ellipse(9, 9, 5, 5, "red", label="b", tool_context=ctx))  # replacing is still allowed


# ---- patterns ---- #












def test_stripes_stay_inside_their_ellipse(ctx):
    ok(T.draw_stripes(100, 100, 25, 15, "#ff0000", count=8, stripe_width=3.5, length_ratio=1.0,
                      opacity=1.0, tool_context=ctx))
    img = canvas.render_layers(store.get_layers(ctx.state))
    paper = canvas.render_layers([]).getpixel((0, 0))
    for x in range(62, 138):
        for y in range(75, 125):
            clearly_outside = ((x - 100) / 25) ** 2 + ((y - 100) / 15) ** 2 > 1.15
            if clearly_outside:
                assert img.getpixel((x, y)) == paper, (x, y)


# ---- editing ---- #
def test_remove_and_reorder(ctx):
    for lab in ("a", "b", "c"):
        ok(T.draw_ellipse(1, 1, 5, 5, "red", label=lab, tool_context=ctx))
    ok(T.set_background("white", tool_context=ctx))
    ok(T.reorder_layer("c", "back", tool_context=ctx))
    assert labels(ctx) == ["background", "c", "a", "b"]       # back = just above the background
    ok(T.reorder_layer("a", "front", tool_context=ctx))
    ok(T.reorder_layer("b", "backward", tool_context=ctx))
    assert labels(ctx) == ["background", "b", "c", "a"]   # b moved one step towards the back
    ok(T.remove_layer("b", tool_context=ctx))
    assert labels(ctx) == ["background", "c", "a"]
    err(T.remove_layer("ghost", tool_context=ctx))
    err(T.reorder_layer("a", "sideways", tool_context=ctx))
    err(T.reorder_layer("ghost", "front", tool_context=ctx))


def test_revert_iteration_and_clear(ctx):
    ok(T.draw_ellipse(1, 1, 5, 5, "red", label="keep", tool_context=ctx))
    ctx.state[store.LAYERS_CHECKPOINT] = list(ctx.state[store.LAYERS])
    ok(T.draw_ellipse(1, 1, 5, 5, "red", label="new", tool_context=ctx))
    ok(T.revert_iteration(tool_context=ctx))
    assert labels(ctx) == ["keep"]
    ok(T.clear_canvas(tool_context=ctx))
    assert labels(ctx) == []


def test_state_values_are_replaced_not_mutated(ctx):
    ok(T.draw_ellipse(1, 1, 5, 5, "red", label="a", tool_context=ctx))
    before = ctx.state[store.LAYERS]
    ok(T.draw_ellipse(1, 1, 5, 5, "red", label="b", tool_context=ctx))
    assert ctx.state[store.LAYERS] is not before and len(before) == 1


# ---- robustness ---- #
def test_render_failure_is_reported_and_state_untouched(ctx, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("renderer exploded")
    monkeypatch.setattr(canvas, "render_layers", boom)
    r = err(T.draw_ellipse(1, 1, 5, 5, "red", tool_context=ctx))
    assert "Nothing was changed" in r["message"] and store.get_layers(ctx.state) == []


def test_unexpected_exception_becomes_error_dict(monkeypatch):
    class Boom:
        @property
        def state(self):
            raise RuntimeError("kaboom")
    r = err(T.draw_ellipse(1, 1, 5, 5, "red", tool_context=Boom()))
    assert "Unexpected error" in r["message"]
    err(T.draw_ellipse(1, 1, 5, 5, "red", tool_context=None))


# ---- critic ---- #
def painted(ctx):
    ok(T.draw_ellipse(100, 100, 25, 25, "red", label="x", tool_context=ctx))


def test_critique_approval_escalates_and_skips_summarization(ctx):
    painted(ctx)
    ctx.state[store.ITERATION] = 3
    r = ok(T.submit_critique(9, True, "Lovely barn.", ["roof"], [], tool_context=ctx))
    assert r["approved"] and ctx.actions.escalate and ctx.actions.skip_summarization
    c = ctx.state[store.CRITIQUE]
    assert c["iteration"] == 3 and c["satisfied"] and c["score"] == 9
    assert "Score: 9/10" in ctx.state[store.CRITIC_FEEDBACK]


def test_critique_not_satisfied_does_not_escalate(ctx):
    painted(ctx)
    r = ok(T.submit_critique(5, False, "Needs work.", ["colour"], ["move left_ear up 20px", "  "],
                             tool_context=ctx))
    assert not r["approved"] and not ctx.actions.escalate and ctx.actions.skip_summarization
    assert ctx.state[store.CRITIQUE]["improvements"] == ["move left_ear up 20px"]
    assert "1. move left_ear up 20px" in ctx.state[store.CRITIC_FEEDBACK]


def test_low_score_approval_is_downgraded(ctx):
    painted(ctx)
    r = ok(T.submit_critique(6, True, "Fine.", ["x"], [], tool_context=ctx))
    assert not r["approved"] and "ignored" in r["note"] and not ctx.actions.escalate
    assert ctx.state[store.CRITIQUE]["improvements"]  # painter still gets something to do


def test_cannot_approve_an_empty_canvas(ctx):
    r = ok(T.submit_critique(10, True, "Perfect!", ["-"], [], tool_context=ctx))
    assert not r["approved"] and not ctx.actions.escalate


@pytest.mark.parametrize("args", [
    (0, False, "s", [], ["x"]), (11, False, "s", [], ["x"]), ("abc", False, "s", [], ["x"]),
    (5, False, "", [], ["x"]), (5, False, "s", [], []), (5, False, "s", [], ["  "]),
])
def test_invalid_critiques_are_rejected_and_do_not_end_the_turn(ctx, args):
    err(T.submit_critique(*args, tool_context=ctx))
    assert not ctx.actions.escalate and not ctx.actions.skip_summarization
    assert not ctx.state.get(store.CRITIQUE)


# ---- the scripted scene ---- #


def test_stripes_layer_and_option_validation(ctx):
    ok(T.draw_stripes(100, 125, 30, 25, "#8a5326", label="grain", tool_context=ctx))
    assert labels(ctx) == ["grain"] and len(store.get_layers(ctx.state)[0]["ops"]) == 1   # one clipped group
    err(T.draw_stripes(100, 125, 30, 25, "red", direction="diagonal", tool_context=ctx))
    err(T.draw_stripes(100, 125, 30, 25, "nope", tool_context=ctx))
    err(T.draw_stripes(100, 125, 30, 25, "red", count=99, tool_context=ctx))
    assert labels(ctx) == ["grain"]


# ---- the scripted scene ---- #
def test_scripted_scene_paints_without_errors_and_looks_right(ctx):
    results = scripted_scene.paint_scene(ctx)
    assert all(r["status"] == "ok" for r in results), [r for r in results if r["status"] != "ok"]
    img = canvas.render_layers(store.get_layers(ctx.state))
    assert img.getpixel((100, 132)) == (217, 160, 91)                       # wall
    assert img.getpixel((100, 160)) == (90, 51, 32)                         # door
    assert img.getpixel((160, 36)) == (255, 210, 63)                        # sun
    assert img.getpixel((20, 5)) != canvas.render_layers([]).getpixel((20, 5))   # sky gradient
    assert len(labels(ctx)) == 12
