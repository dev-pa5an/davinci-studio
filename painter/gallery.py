"""Read the drawings (and their sidecar metadata) that a run has produced.

Pure file reading: no ADK, no Streamlit. The dashboard polls this while the agents work.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_NAME = re.compile(r"^round_(\d+)\.png$")


@dataclass(frozen=True)
class Drawing:
    path: Path
    iteration: int
    mtime: float
    painter_notes: str = ""
    layers: Optional[int] = None
    critique: Optional[dict] = None

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def score(self) -> Optional[int]:
        return (self.critique or {}).get("score")


def _read_sidecar(png: Path) -> dict:
    try:
        data = json.loads(png.with_suffix(".json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}  # missing, or caught mid-write: the next poll will get it


def list_drawings(directory, since: Optional[float] = None) -> list:
    """Drawings in `directory`, oldest first.

    since: only drawings modified at or after this unix time (minus 1s of slack). Used so the dashboard
    never shows the previous run's files while a new run is starting.
    """
    out = []
    try:
        entries = list(Path(directory).iterdir())
    except OSError:
        return []
    for p in entries:
        m = _NAME.match(p.name)
        if not m:
            continue
        try:
            mtime = p.stat().st_mtime
        except OSError:
            continue
        if since is not None and mtime < since - 1.0:
            continue
        side = _read_sidecar(p)
        out.append(Drawing(path=p, iteration=int(m.group(1)), mtime=mtime,
                           painter_notes=str(side.get("painter_notes") or ""),
                           layers=side.get("layers"),
                           critique=side.get("critique") if isinstance(side.get("critique"), dict) else None))
    out.sort(key=lambda d: d.iteration)
    return out
