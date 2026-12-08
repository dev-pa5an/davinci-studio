import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import stubs  # noqa: E402

stubs.install()


@pytest.fixture
def paintings_dir(tmp_path, monkeypatch):
    from painter import config
    d = tmp_path / "paintings"
    monkeypatch.setattr(config, "PAINTINGS_DIR", d)
    return d


@pytest.fixture
def ctx():
    return stubs.FakeToolContext()
