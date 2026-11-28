import json
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

import main
from conftest import ROOT

# ---------- unit tests (no models needed) ----------

@pytest.mark.parametrize(
    "a, b, expected",
    [
        ([0, 0, 10, 10], [0, 0, 10, 10], 1.0),          # identical
        ([0, 0, 10, 10], [20, 20, 30, 30], 0.0),        # disjoint
        ([0, 0, 10, 10], [10, 0, 20, 10], 0.0),         # touching edge only
        ([0, 0, 10, 10], [5, 0, 15, 10], 50 / 150),     # half overlap
        ([0, 0, 10, 10], [2, 2, 4, 4], 4 / 100),        # contained
        ([0, 0, 0, 0], [0, 0, 0, 0], 0.0),              # degenerate
    ],
)
def test_calculate_iou(a, b, expected):
    assert main.calculate_iou(a, b) == pytest.approx(expected)


def test_iou_is_symmetric():
    a, b = [3, 4, 50, 60], [20, 10, 80, 90]
    assert main.calculate_iou(a, b) == pytest.approx(main.calculate_iou(b, a))


@pytest.mark.parametrize(
    "box, ok",
    [
        ([0, 0, 50, 50], True),        # 2500 px on a 640x480 frame
        ([0, 0, 5, 5], False),         # 25 px  < MIN_GUN_AREA_PX
        ([0, 0, 400, 300], False),     # 39% of frame > MAX_GUN_AREA_RATIO
    ],
)
def test_gun_box_filter(box, ok):
    assert main.is_valid_gun_box(box, 640 * 480) is ok


def test_written_codec_reads_fourcc(tmp_path):
    path = str(tmp_path / "v.mp4")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 5, (64, 48))
    for _ in range(3):
        out.write(np.zeros((48, 64, 3), dtype=np.uint8))
    out.release()
    assert main.written_codec(path) in ("mp4v", "fmp4")


def test_finalize_video_reencodes_mp4v_to_h264(tmp_path):
    raw = str(tmp_path / "x_raw.mp4")
    final = str(tmp_path / "x.mp4")
    out = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), 5, (64, 48))
    for i in range(5):
        out.write(np.full((48, 64, 3), i * 40, dtype=np.uint8))
    out.release()

    main.finalize_video(raw, final)

    assert os.path.exists(final) and not os.path.exists(raw)
    assert main.written_codec(final) in ("avc1", "h264")


def test_missing_input_video_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        main.process_video(str(tmp_path / "nope.mp4"), str(tmp_path / "o.mp4"), str(tmp_path / "ev"), models={})


# ---------- integration tests (real models, tests/data/sample.mp4) ----------

@pytest.mark.integration
def test_process_video_on_sample(models, sample_video, tmp_path, in_repo_root):
    output = str(tmp_path / "out.mp4")
    stats = main.process_video(sample_video, output, str(tmp_path / "evidence"), models)

    assert stats["frames_processed"] == 30
    assert stats["persons_detected"] > 0, "sample has people in every frame"
    assert stats["vehicles_detected"] > 0, "sample has a bus in every frame"
    assert stats["output_codec"] in ("avc1", "h264"), "output must be browser playable"

    cap = cv2.VideoCapture(output)
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 30
    cap.release()


@pytest.mark.integration
def test_cli_writes_video_and_summary(sample_video, tmp_path):
    output = tmp_path / "cli_out.mp4"
    env = dict(os.environ, INPUT_VIDEO=sample_video, OUTPUT_VIDEO=str(output), EVIDENCE_DIR=str(tmp_path / "ev"))
    result = subprocess.run([sys.executable, "main.py"], cwd=ROOT, env=env, capture_output=True, text=True)

    assert result.returncode == 0, result.stderr[-2000:]
    assert output.exists()
    summary = json.loads((tmp_path / "cli_out_summary.json").read_text())
    assert summary["frames_processed"] == 30
