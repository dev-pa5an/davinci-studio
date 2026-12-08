import json
import os
import time

from painter import gallery


def make(d, n, critique=None, notes="", age=0.0):
    png = d / f"drawing{n:03d}.png"
    png.write_bytes(b"png")
    if critique is not None or notes:
        (d / f"drawing{n:03d}.json").write_text(json.dumps({"critique": critique, "painter_notes": notes, "layers": 5}))
    if age:
        t = time.time() - age
        os.utime(png, (t, t))
    return png


def test_lists_oldest_first_and_ignores_other_files(tmp_path):
    for n in (10, 2, 1):
        make(tmp_path, n)
    (tmp_path / "drawing_final.png").write_bytes(b"x")
    (tmp_path / "tmpabcd.png").write_bytes(b"x")
    (tmp_path / "run_summary.json").write_text("{}")
    (tmp_path / "archive").mkdir()
    assert [d.iteration for d in gallery.list_drawings(tmp_path)] == [1, 2, 10]


def test_reads_sidecar_metadata(tmp_path):
    make(tmp_path, 1, critique={"score": 7, "summary": "ok"}, notes="added roof")
    make(tmp_path, 2)
    d1, d2 = gallery.list_drawings(tmp_path)
    assert d1.score == 7 and d1.critique["summary"] == "ok" and d1.painter_notes == "added roof" and d1.layers == 5
    assert d2.score is None and d2.critique is None and d2.painter_notes == ""
    assert d1.name == "drawing001.png"


def test_corrupt_or_half_written_sidecar_is_ignored(tmp_path):
    make(tmp_path, 1)
    (tmp_path / "drawing001.json").write_text('{"critique": {"sco')
    (d,) = gallery.list_drawings(tmp_path)
    assert d.critique is None
    (tmp_path / "drawing001.json").write_text("[1, 2]")
    assert gallery.list_drawings(tmp_path)[0].critique is None


def test_since_filters_out_previous_runs(tmp_path):
    make(tmp_path, 1, age=600)
    make(tmp_path, 2)
    assert [d.iteration for d in gallery.list_drawings(tmp_path, since=time.time() - 60)] == [2]
    assert len(gallery.list_drawings(tmp_path)) == 2


def test_missing_directory_is_empty(tmp_path):
    assert gallery.list_drawings(tmp_path / "nope") == []
