import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SAMPLE_VIDEO = ROOT / "tests" / "data" / "sample.mp4"
MODEL_FILES = ["best.pt", "vehicle_detection.pt", "license_plate.pt", "yolov8n.pt"]


def models_available():
    return all((ROOT / "models" / m).exists() for m in MODEL_FILES)


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: needs the real models (run `dvc pull` first)")


def pytest_collection_modifyitems(config, items):
    if models_available():
        return
    skip = pytest.mark.skip(reason="models/ not present - run `dvc pull` to enable integration tests")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def sample_video():
    return str(SAMPLE_VIDEO)


@pytest.fixture
def in_repo_root(monkeypatch):
    """main.py uses repo-relative model paths."""
    monkeypatch.chdir(ROOT)
    return ROOT


@pytest.fixture(scope="session")
def models():
    import main

    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        return main.load_models()
    finally:
        os.chdir(cwd)
