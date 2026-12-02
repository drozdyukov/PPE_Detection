import io

import pytest
from PIL import Image

from ppe_detection.jobs import Workspace


@pytest.fixture
def workspace(tmp_path):
    return Workspace(
        tmp_path / "jobs",
        tmp_path / "data.yaml",
        tmp_path / "gate.toml",
        tmp_path / "seed.pt",
        tmp_path / "annotations.sqlite3",
        "cpu",
    )


@pytest.fixture
def photo():
    with io.BytesIO() as data:
        Image.new("RGB", (32, 24), (18, 30, 55)).save(data, format="PNG")
        return data.getvalue()
