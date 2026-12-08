"""Paint a small house scene by calling the tools directly (no LLM).

Used by tests as a deterministic stand-in for the painter, and handy for eyeballing the renderer:
    python -c "import sys; sys.path[:0]=['.','tests']; import stubs; stubs.install(); import scripted_scene as s; s.main()"
(the stubs line is only needed when google-adk is not installed)
"""
from painter import tools as T

WALL, ROOF, DOOR, GLASS = "#d9a05b", "#a23b2a", "#5a3320", "#bfe6ff"


def paint_scene(ctx, upto=None):
    """Run the first `upto` steps (all if None). Step 0 is set_plan; the next 7 steps add 7 layers.

    Returns the list of tool results (all must have status "ok").
    """
    tc = ctx
    steps = [
        lambda: T.set_plan(
            ["sky gradient", "grass hill", "ground shadow", "chimney", "walls", "roof", "door", "windows",
             "sun", "tree"],
            ["wall=#d9a05b", "roof=#a23b2a", "door=#5a3320", "glass=#bfe6ff"],
            ["walls", "pitched roof", "door", "two windows", "chimney"], tool_context=tc),
        lambda: T.set_background("#9fd3ff", "#eaf6ff", tool_context=tc),
        lambda: T.draw_ellipse(100, 205, 150, 45, "#79b45a", label="hill", tool_context=tc),
        lambda: T.draw_ellipse(100, 171, 60, 5, "#2f4f2f", label="shadow", opacity=0.35, blur=2, tool_context=tc),
        lambda: T.draw_rounded_rect(128, 70, 10, 28, "#7a3b2e", label="chimney", tool_context=tc),
        lambda: T.draw_rounded_rect(100, 132, 76, 56, WALL, label="walls", outline="#8a5a2b",
                                    outline_width=0.8, tool_context=tc),
        lambda: T.draw_polygon([52, 98, 100, 58, 148, 98], ROOF, label="roof", smooth=False,
                               outline="#6b2418", outline_width=0.8, tool_context=tc),
        lambda: T.draw_rounded_rect(100, 150, 16, 26, DOOR, label="door", corner_radius=3, tool_context=tc),
        lambda: T.draw_rounded_rect(74, 125, 16, 16, GLASS, label="window_left", outline=DOOR,
                                    outline_width=1.2, tool_context=tc),
        lambda: T.draw_rounded_rect(126, 125, 16, 16, GLASS, label="window_right", outline=DOOR,
                                    outline_width=1.2, tool_context=tc),
        lambda: T.draw_regular_polygon(160, 36, 13, 10, "#ffd23f", label="sun", star=True, inner_ratio=0.7,
                                       tool_context=tc),
        lambda: T.draw_rounded_rect(36, 158, 5, 16, DOOR, label="trunk", tool_context=tc),
        lambda: T.draw_regular_polygon(36, 132, 22, 3, "#2f7a3a", label="pine", tool_context=tc),
    ]
    return [s() for s in steps[:upto]]


def main():
    import sys
    from types import SimpleNamespace
    from painter import canvas, store
    ctx = SimpleNamespace(state={}, actions=SimpleNamespace(escalate=False, skip_summarization=False))
    results = paint_scene(ctx)
    bad = [r for r in results if r.get("status") != "ok"]
    print(f"{len(results)} tool calls, {len(bad)} errors", bad)
    img = canvas.render_layers(store.get_layers(ctx.state))
    out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/scripted_scene.png"
    canvas.save_png_atomic(img, out)
    canvas.save_png_atomic(canvas.add_grid(img), out.replace(".png", "_grid.png"))
    print("saved", out)


if __name__ == "__main__":
    main()
