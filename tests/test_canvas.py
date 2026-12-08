import pytest
from PIL import Image, ImageColor

from painter import canvas, config

PAPER = ImageColor.getrgb(canvas.PAPER)


def L(*ops, label="x"):
    return {"label": label, "desc": "", "ops": list(ops)}


def ellipse(**kw):
    base = {"t": "ellipse", "cx": 100, "cy": 100, "rx": 25, "ry": 25, "rot": 0, "fill": "#ff0000",
            "stroke": None, "sw": 0, "op": 1.0, "blur": 0}
    base.update(kw)
    return base


def test_blank_canvas_is_paper():
    img = canvas.render_layers([])
    assert img.size == (200, 200) == (config.CANVAS_SIZE,) * 2
    assert img.getpixel((0, 0)) == PAPER and img.getpixel((199, 199)) == PAPER


def test_ellipse_fills_center_not_corner():
    img = canvas.render_layers([L(ellipse())])
    assert img.getpixel((100, 100)) == (255, 0, 0)
    assert img.getpixel((5, 5)) == PAPER
    assert img.getpixel((100, 70)) == PAPER  # just outside ry=25


def test_rotation_moves_the_long_axis():
    flat = canvas.render_layers([L(ellipse(rx=50, ry=8))])
    tilted = canvas.render_layers([L(ellipse(rx=50, ry=8, rot=90))])
    assert flat.getpixel((140, 100)) == (255, 0, 0) and tilted.getpixel((140, 100)) == PAPER
    assert tilted.getpixel((100, 140)) == (255, 0, 0)


def test_background_gradient_and_flat():
    img = canvas.render_layers([L({"t": "bg", "top": "#000000", "bottom": "#ffffff"})])
    assert sum(img.getpixel((5, 0))) < 40 and sum(img.getpixel((5, 199))) > 725
    flat = canvas.render_layers([L({"t": "bg", "top": "#102030", "bottom": None})])
    assert flat.getpixel((100, 100)) == (16, 32, 48)


def test_later_layers_cover_earlier_ones():
    img = canvas.render_layers([L(ellipse(fill="#ff0000")), L(ellipse(rx=10, ry=10, fill="#0000ff"))])
    assert img.getpixel((100, 100)) == (0, 0, 255) and img.getpixel((100, 85)) == (255, 0, 0)


def test_opacity_and_blur_blend():
    img = canvas.render_layers([L(ellipse(op=0.5))])
    r, g, b = img.getpixel((100, 100))
    assert r > 200 and 90 < g < 160
    soft = canvas.render_layers([L(ellipse(blur=3))])
    assert soft.getpixel((100, 73)) != PAPER  # blur leaks past the radius
    assert soft.getpixel((100, 100)) == (255, 0, 0)


def test_clip_confines_children():
    big = ellipse(rx=175, ry=175, fill="#00ff00")
    clip = {"t": "clip", "clip": {"t": "ellipse", "cx": 100, "cy": 100, "rx": 20, "ry": 20, "rot": 0},
            "children": [big]}
    img = canvas.render_layers([L(clip)])
    assert img.getpixel((100, 100)) == (0, 255, 0)
    assert img.getpixel((100, 62)) == PAPER and img.getpixel((3, 3)) == PAPER


def test_taper_is_narrower_at_the_end():
    stroke = {"t": "stroke", "pts": [[25, 100], [175, 100]], "smooth": False, "w": 10,
              "taper": True, "color": "#000000", "op": 1.0}
    img = canvas.render_layers([L(stroke)])

    def thickness(x):
        return sum(1 for y in range(75, 125) if img.getpixel((x, y))[0] < 128)

    assert thickness(40) > thickness(165) > 0


def test_polygon_smooth_and_rounded_helpers():
    tri = [(0, 0), (100, 0), (50, 80)]
    assert len(canvas.catmull_rom(tri, True)) > len(tri)
    assert len(canvas.rounded_polygon(tri, 10)) > len(tri)
    assert canvas.catmull_rom([(0, 0), (1, 1)], False) == [(0, 0), (1, 1)]


def test_render_is_deterministic():
    layers = [L(ellipse(blur=2, op=0.7)), L(ellipse(cx=75, fill="#00f"))]
    assert canvas.to_png_bytes(canvas.render_layers(layers)) == canvas.to_png_bytes(canvas.render_layers(layers))


def test_unknown_op_raises():
    with pytest.raises(ValueError):
        canvas.render_layers([L({"t": "nope"})])


def test_save_is_atomic_and_load_validates(tmp_path):
    img = canvas.render_layers([L(ellipse())])
    p = tmp_path / "sub" / "a.png"
    canvas.save_png_atomic(img, p)
    assert [f.name for f in p.parent.iterdir()] == ["a.png"]  # no temp files left
    assert canvas.load_png(p).size == img.size
    Image.new("RGB", (10, 10)).save(tmp_path / "small.png")
    with pytest.raises(ValueError):
        canvas.load_png(tmp_path / "small.png")
    (tmp_path / "bad.png").write_bytes(b"not a png")
    with pytest.raises(Exception):
        canvas.load_png(tmp_path / "bad.png")


def test_views_keep_size_and_change_pixels():
    img = canvas.render_layers([])
    k = config.VIEW_SCALE
    for view in (canvas.add_grid(img), canvas.add_rulers(img)):
        assert view.size == (img.width * k, img.height * k)   # agents see an enlarged copy
        assert view.tobytes() != img.resize(view.size).tobytes()
    assert canvas.add_rulers(img).getpixel((130 * k, 130 * k)) == canvas.add_rulers(img).getpixel((131 * k, 131 * k)) == PAPER  # rulers: edges only
