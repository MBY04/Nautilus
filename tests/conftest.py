import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path, monkeypatch):
    """Every test gets its own empty data directory and database."""
    monkeypatch.setenv("NAUTILUS_DATA_DIR", str(tmp_path / "data"))
    yield tmp_path / "data"
