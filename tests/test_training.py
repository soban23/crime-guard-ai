"""Tests for training/train_gun_detection.py. These never train a model: they check data preparation,
config generation and MLflow logging on a tiny synthetic dataset."""

import importlib.util
import json
import os
import random

import cv2
import numpy as np
import pytest
import yaml

from conftest import ROOT

_spec = importlib.util.spec_from_file_location("tgd", ROOT / "training" / "train_gun_detection.py")
tgd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tgd)

W, H = 100, 80


def make_video(path, n_frames=6):
    path.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5, (W, H))
    for i in range(n_frames):
        out.write(np.full((H, W, 3), i * 30, dtype=np.uint8))
    out.release()


@pytest.fixture
def tiny_dataset(tmp_path):
    """Gun_Action_Recognition_Dataset layout: <Category>/<video>/video.mp4 + label.json (COCO-style)."""
    root = tmp_path / "dataset"
    gun_dir = root / "Handgun" / "clip1"
    make_video(gun_dir / "video.mp4")
    # one handgun box on frame index 0 (COCO image_id 1): x=10, y=20, w=30, h=40
    (gun_dir / "label.json").write_text(json.dumps(
        {"annotations": [{"image_id": 1, "bbox": [10, 20, 30, 40]}]}
    ))
    make_video(root / "No_Gun" / "clip2" / "video.mp4")
    return root


def test_extract_and_convert_writes_yolo_labels(tiny_dataset, tmp_path):
    random.seed(0)
    out = tmp_path / "yolo"
    tgd.extract_and_convert(tiny_dataset, out, frame_skip=1, frame_skip_no_gun=1, train_split=0.5)

    labels = list(out.glob("*/labels/*.txt"))
    images = list(out.glob("*/images/*.jpg"))
    assert len(images) == len(labels) > 0

    gun_label = [p for p in labels if p.name.startswith("Handgun_clip1_f00000")]
    assert len(gun_label) == 1
    cls, xc, yc, w, h = gun_label[0].read_text().split()
    assert cls == "0"  # Handgun
    assert float(xc) == pytest.approx((10 + 15) / W)
    assert float(yc) == pytest.approx((20 + 20) / H)
    assert float(w) == pytest.approx(30 / W)
    assert float(h) == pytest.approx(40 / H)

    # every No_Gun frame is kept as an empty (background) label
    no_gun = [p for p in labels if p.name.startswith("No_Gun")]
    assert no_gun and all(p.read_text() == "" for p in no_gun)


def test_split_is_by_video_not_by_frame(tiny_dataset, tmp_path):
    random.seed(1)
    out = tmp_path / "yolo"
    tgd.extract_and_convert(tiny_dataset, out, frame_skip=1, frame_skip_no_gun=1, train_split=0.5)
    for clip in ("Handgun_clip1", "No_Gun_clip2"):
        splits = {p.parts[-3] for p in out.glob(f"*/images/{clip}_*.jpg")}
        assert len(splits) <= 1, f"{clip} frames leaked into both train and val"


def test_create_yaml(tmp_path):
    cfg = yaml.safe_load(open(tgd.create_yaml(tmp_path)))
    assert cfg["nc"] == 2
    assert cfg["names"] == {0: "Handgun", 1: "Machine_Gun"}
    assert cfg["train"] == "train/images" and cfg["val"] == "val/images"


def test_setup_mlflow_enable_disable(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_EXPERIMENT_NAME", raising=False)
    try:
        assert tgd.setup_mlflow("") is False
        assert "MLFLOW_TRACKING_URI" not in os.environ

        assert tgd.setup_mlflow("file:./somewhere", "exp-x") is True
        assert os.environ["MLFLOW_TRACKING_URI"] == "file:./somewhere"
        assert os.environ["MLFLOW_EXPERIMENT_NAME"] == "exp-x"
    finally:
        tgd.settings.update({"mlflow": False})


def test_log_validation_to_mlflow(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    # MLflow 3.x refuses the plain-folder store unless opted in; fine for a throwaway test store
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    uri = (tmp_path / "mlruns").as_uri()
    metrics = {"map50": 0.81, "map50_95": 0.52, "precision": 0.84, "recall": 0.77}

    run_id = tgd.log_validation_to_mlflow(metrics, "models/best.pt", uri, experiment="test-exp")

    run = mlflow.tracking.MlflowClient(tracking_uri=uri).get_run(run_id)
    assert run.data.metrics == pytest.approx(metrics)
    assert run.data.params["model_path"] == "models/best.pt"
    assert run.data.tags["stage"] == "validation"


def test_cli_help_runs_without_training():
    import subprocess
    import sys

    r = subprocess.run([sys.executable, str(ROOT / "training" / "train_gun_detection.py"), "--help"],
                       capture_output=True, text=True)
    assert r.returncode == 0
    for flag in ("--mlflow_uri", "--metrics_out", "--prepare", "--train", "--val"):
        assert flag in r.stdout
