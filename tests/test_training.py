"""Tests for training/train_gun_detection.py. These never train a model: they check data preparation,
config generation and MLflow logging on a tiny synthetic dataset."""

import hashlib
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


def _split_of_each_clip(out):
    """Map clip folder name -> 'train' or 'val', read from the extracted image file names."""
    return {p.stem.rsplit("_f", 1)[0]: p.parts[-3] for p in out.glob("*/images/*.jpg")}


def test_same_seed_gives_identical_split(tmp_path):
    root = tmp_path / "dataset"
    for i in range(8):  # No_Gun frames are always saved, so every clip shows up in exactly one split
        make_video(root / "No_Gun" / f"clip{i}" / "video.mp4", n_frames=1)

    splits = []
    for run, prior_seed in enumerate((0, 999)):  # different global RNG state before each run
        random.seed(prior_seed)
        out = tmp_path / f"yolo{run}"
        tgd.extract_and_convert(root, out, frame_skip_no_gun=1, train_split=0.5, seed=42)
        splits.append(_split_of_each_clip(out))

    assert len(splits[0]) == 8
    assert set(splits[0].values()) == {"train", "val"}
    assert splits[0] == splits[1]


def test_validate_model_uses_dataset_yaml(tmp_path, monkeypatch):
    calls = {}

    class FakeBox:
        map50, map, mp, mr = 0.8, 0.5, 0.7, 0.6
        ap50 = [0.9, 0.7]

    class FakeYOLO:
        def __init__(self, path):
            calls["model"] = path

        def val(self, **kwargs):
            calls["val_kwargs"] = kwargs
            return type("Metrics", (), {"box": FakeBox})()

    monkeypatch.setattr(tgd, "YOLO", FakeYOLO)
    yaml_path = tmp_path / "gun_detection.yaml"

    result = tgd.validate_model(tmp_path / "best.pt", yaml_path)

    assert calls["model"] == str(tmp_path / "best.pt")
    assert calls["val_kwargs"] == {"data": str(yaml_path)}
    assert result["map50"] == pytest.approx(0.8)
    assert result["ap50_Machine_Gun"] == pytest.approx(0.7)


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


_reg_spec = importlib.util.spec_from_file_location("register_model", ROOT / "training" / "register_model.py")
reg = importlib.util.module_from_spec(_reg_spec)
_reg_spec.loader.exec_module(reg)


def test_register_model_creates_version_and_alias(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    from mlflow.tracking import MlflowClient

    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    # keep artifacts inside tmp_path (the sqlite default would be ./mlruns in the working directory)
    client.create_experiment(reg.DEFAULT_EXPERIMENT, artifact_location=(tmp_path / "artifacts").as_uri())

    model = tmp_path / "best.pt"
    model.write_bytes(b"fake weights")
    metrics_file = tmp_path / "metrics.json"
    metrics_file.write_text(json.dumps({"map50": 0.81, "recall": 0.77, "note": "ignored"}))

    result = reg.register_model(model, uri, name="test-model", alias="production", metrics_path=metrics_file)

    expected_sha = hashlib.sha256(b"fake weights").hexdigest()
    assert result["version"] == "1"
    assert result["sha256"] == expected_sha
    assert result["url"] is None  # not a DagsHub URI

    mv = client.get_model_version("test-model", "1")
    assert mv.run_id == result["run_id"]
    # the sqlite store returns int versions here and str elsewhere, so compare as str
    assert str(client.get_model_version_by_alias("test-model", "production").version) == "1"

    run = client.get_run(result["run_id"])
    assert run.info.run_name == "register-best"
    assert run.data.tags["stage"] == "registration"
    assert run.data.params == {
        "model_file": "best.pt",
        "model_size_bytes": str(len(b"fake weights")),
        "model_sha256": expected_sha,
    }
    assert run.data.metrics == pytest.approx({"map50": 0.81, "recall": 0.77})

    # only the single .pt file is uploaded
    artifacts = [a.path for a in client.list_artifacts(result["run_id"], "model")]
    assert artifacts == ["model/best.pt"]
    downloaded = mlflow.artifacts.download_artifacts(f"runs:/{result['run_id']}/model/best.pt", dst_path=str(tmp_path / "dl"))
    assert hashlib.sha256(open(downloaded, "rb").read()).hexdigest() == expected_sha

    # registering again creates version 2 and moves the alias
    assert reg.register_model(model, uri, name="test-model", alias="production")["version"] == "2"
    assert str(client.get_model_version_by_alias("test-model", "production").version) == "2"


def test_register_model_missing_file_error(tmp_path):
    with pytest.raises(reg.RegistrationError, match="python -m dvc pull models.dvc"):
        reg.register_model(tmp_path / "nope.pt", "sqlite:///unused.db")


def test_register_model_requires_tracking_uri(tmp_path):
    model = tmp_path / "best.pt"
    model.write_bytes(b"x")
    with pytest.raises(reg.RegistrationError, match="tracking URI"):
        reg.register_model(model, "")


def test_register_model_cli_exits_with_message(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        reg.main(["--model_path", str(tmp_path / "nope.pt"), "--mlflow_uri", "sqlite:///unused.db"])
    assert "dvc pull models.dvc" in str(exc.value)


def test_register_defaults_match_training_and_params():
    assert reg.DEFAULT_EXPERIMENT == tgd.MLFLOW_EXPERIMENT
    params = yaml.safe_load(open(ROOT / "params.yaml"))["mlflow"]
    assert params == {
        "experiment": reg.DEFAULT_EXPERIMENT,
        "registered_model_name": reg.DEFAULT_MODEL_NAME,
        "alias": reg.DEFAULT_ALIAS,
    }
    assert reg.dagshub_model_url("https://dagshub.com/u/r.mlflow", "m", "3") == \
        "https://dagshub.com/u/r.mlflow/#/models/m/versions/3"


def test_cli_help_runs_without_training():
    import subprocess
    import sys

    r = subprocess.run([sys.executable, str(ROOT / "training" / "train_gun_detection.py"), "--help"],
                       capture_output=True, text=True)
    assert r.returncode == 0
    for flag in ("--mlflow_uri", "--metrics_out", "--prepare", "--train", "--val", "--seed"):
        assert flag in r.stdout
