"""Tests for monitoring/: metrics, prediction log, drift check and retrain trigger. Offline, no models."""

import json
import shutil
from pathlib import Path

import pytest

from conftest import ROOT

pytest.importorskip("prometheus_client")
flask = pytest.importorskip("flask")

from prometheus_client import REGISTRY  # noqa: E402

from monitoring import build_reference, drift, logger, metrics, retrain_trigger  # noqa: E402
from monitoring.features import DRIFT_FEATURES, count_getaway_alerts  # noqa: E402

# Evidently and its litestar dependency emit deprecation warnings from inside their own code
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

SUMMARY = {  # same keys main.py writes to <output>_summary.json
    "persons_detected": 1200, "guns_detected": 40, "vehicles_detected": 300, "plates_detected": 90,
    "armed_persons": 25, "evidence_saved": 31, "threat_frames": 60, "frames_processed": 500,
    "fps_input": 25, "resolution": "1280x720", "processing_seconds": 62.5, "processing_fps": 8.0,
    "output_codec": "h264",
}
EVIDENCE = ["person_id3_frame10.jpg", "getaway_frame12_v0.jpg", "getaway_plate_frame12_v0.jpg",
            "getaway_frame13_v1.jpg"]
SAMPLE_LOG = ROOT / "monitoring" / "sample_predictions.jsonl"
REFERENCE = ROOT / "monitoring" / "reference" / "reference.csv"


def value(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Each test runs in its own temp folder, so relative defaults (logs/, reports/) can never touch the repo
    or another test. The prediction log env var points inside tmp_path too."""
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("PREDICTION_LOG", str(work / "logs" / "predictions.jsonl"))
    return work


@pytest.fixture
def sample_log(tmp_path):
    """Private copy of the committed (synthetic, drifted) sample log."""
    return Path(shutil.copy(SAMPLE_LOG, tmp_path / "sample_predictions.jsonl"))


@pytest.fixture
def reference_csv(tmp_path):
    """Private copy of the committed (synthetic) reference set."""
    return Path(shutil.copy(REFERENCE, tmp_path / "reference.csv"))


@pytest.fixture
def params_file(tmp_path):
    path = tmp_path / "params.yaml"
    path.write_text("monitoring:\n  min_rows: 10\n  drift_share_threshold: 0.5\n  max_error_rate: 0.2\n")
    return path


# ---------- metrics ----------

def test_record_summary_increments_metrics():
    before = {
        "videos": value("crimeguard_videos_processed_total"),
        "frames": value("crimeguard_frames_processed_total"),
        "gun": value("crimeguard_detections_total", **{"class": "gun"}),
        "person": value("crimeguard_detections_total", **{"class": "person"}),
        "armed": value("crimeguard_armed_person_alerts_total"),
        "getaway": value("crimeguard_getaway_vehicle_alerts_total"),
        "latency_n": value("crimeguard_pipeline_duration_seconds_count"),
    }
    metrics.record_summary(SUMMARY, latency_s=70.2, evidence_files=EVIDENCE)

    assert value("crimeguard_videos_processed_total") == before["videos"] + 1
    assert value("crimeguard_frames_processed_total") == before["frames"] + 500
    assert value("crimeguard_detections_total", **{"class": "gun"}) == before["gun"] + 40
    assert value("crimeguard_detections_total", **{"class": "person"}) == before["person"] + 1200
    assert value("crimeguard_armed_person_alerts_total") == before["armed"] + 25
    assert value("crimeguard_getaway_vehicle_alerts_total") == before["getaway"] + 2  # not the plate file
    assert value("crimeguard_pipeline_duration_seconds_count") == before["latency_n"] + 1
    assert value("crimeguard_processing_fps") == 8.0


def test_getaway_count_prefers_summary_key():
    assert count_getaway_alerts({"getaway_vehicles": 5}, EVIDENCE) == 5
    assert count_getaway_alerts({}, EVIDENCE) == 2
    assert count_getaway_alerts({}) == 0


def _dummy_app():
    app = flask.Flask("dummy")
    metrics.register_metrics_route(app)

    @app.route("/ok")
    @metrics.track_request("ok")
    def ok():
        return {"ok": True}

    @app.route("/bad")
    @metrics.track_request("bad")
    def bad():
        return flask.jsonify({"error": "missing"}), 400

    @app.route("/boom")
    @metrics.track_request("boom")
    def boom():
        raise RuntimeError("pipeline crashed")

    @app.route("/gone")
    @metrics.track_request("gone")
    def gone():
        flask.abort(404)

    return app


def test_metrics_route_returns_prometheus_text():
    client = _dummy_app().test_client()
    client.get("/ok")
    r = client.get("/metrics")
    assert r.status_code == 200
    assert r.content_type.startswith("text/plain")
    body = r.get_data(as_text=True)
    assert "# TYPE crimeguard_http_requests_total counter" in body
    assert 'crimeguard_http_requests_total{endpoint="ok",status="200"}' in body
    assert 'crimeguard_detections_total{class="plate"}' in body


def test_track_request_counts_requests_and_errors():
    client = _dummy_app().test_client()
    ok_before = value("crimeguard_http_requests_total", endpoint="ok", status="200")
    bad_before = value("crimeguard_http_request_errors_total", endpoint="bad", status="400")
    boom_before = value("crimeguard_http_request_errors_total", endpoint="boom", status="500")
    gone_before = value("crimeguard_http_request_errors_total", endpoint="gone", status="404")

    assert client.get("/ok").status_code == 200
    assert client.get("/bad").status_code == 400
    assert client.get("/boom").status_code == 500
    assert client.get("/gone").status_code == 404

    assert value("crimeguard_http_requests_total", endpoint="ok", status="200") == ok_before + 1
    assert value("crimeguard_http_request_errors_total", endpoint="ok", status="200") == 0
    assert value("crimeguard_http_request_errors_total", endpoint="bad", status="400") == bad_before + 1
    assert value("crimeguard_http_request_errors_total", endpoint="boom", status="500") == boom_before + 1
    assert value("crimeguard_http_request_errors_total", endpoint="gone", status="404") == gone_before + 1
    assert value("crimeguard_http_request_duration_seconds_count", endpoint="boom", status="500") >= 1


# ---------- prediction log ----------

def test_logger_writes_valid_jsonl(tmp_path, monkeypatch):
    log = tmp_path / "logs" / "predictions.jsonl"
    monkeypatch.setenv("PREDICTION_LOG", str(log))

    assert logger.log_prediction(SUMMARY, "abc123", 70.25, EVIDENCE) == log
    logger.log_prediction({**SUMMARY, "frames_processed": 250}, "def456", 31.0)
    logger.log_failure(504, 3600.0, run_id="ghi789")

    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    rows = [json.loads(line) for line in lines]  # every line is valid JSON
    first = rows[0]
    assert first["run_id"] == "abc123" and first["status"] == "ok"
    assert first["latency_s"] == 70.25
    assert first["frames_processed"] == 500 and first["processing_fps"] == 8.0
    assert first["detections"] == {"person": 1200, "gun": 40, "vehicle": 300, "plate": 90}
    assert first["alerts"] == {"armed_person": 25, "getaway_vehicle": 2}
    assert "timestamp" in first
    # nothing but numbers and ids: no resolution/codec strings, no file names
    assert "resolution" not in first and "output_codec" not in first
    assert "jpg" not in lines[0]
    assert (rows[2]["status"], rows[2]["status_code"], rows[2]["run_id"]) == ("error", 504, "ghi789")
    assert logger.read_predictions() == rows


def test_logger_default_path(monkeypatch):
    monkeypatch.delenv("PREDICTION_LOG", raising=False)
    assert logger.prediction_log_path().as_posix() == "logs/predictions.jsonl"


# ---------- drift ----------

def _write_log(path, summaries):
    with open(path, "w", encoding="utf-8") as f:
        for i, s in enumerate(summaries):
            f.write(json.dumps(logger.build_record(s, f"run{i}", 1.0)) + "\n")
    return path


def test_drift_same_data_no_drift(tmp_path, params_file):
    summaries = build_reference.synthetic_summaries(30, seed=7)
    ref = build_reference.write_reference_csv(build_reference.features_frame(summaries), tmp_path / "ref.csv")
    log = _write_log(tmp_path / "pred.jsonl", summaries)

    result = drift.run_drift(log, ref, out_dir=tmp_path / "reports", params_path=params_file)

    assert result["drift_detected"] is False
    assert result["drifted_features"] == []
    assert result["n_current"] == result["n_reference"] == 30
    assert (tmp_path / "reports" / "drift_report.html").stat().st_size > 1000
    on_disk = json.loads((tmp_path / "reports" / "drift.json").read_text())
    assert {"drift_detected", "drift_share", "drifted_features", "n_current", "n_reference"} <= on_disk.keys()


def test_drift_shifted_sample_detects_drift(tmp_path, params_file, sample_log, reference_csv):
    result = drift.run_drift(sample_log, reference_csv, out_dir=tmp_path / "reports", params_path=params_file)
    assert result["drift_detected"] is True
    assert result["drift_share"] >= 0.5
    assert set(result["drifted_features"]) <= set(DRIFT_FEATURES)
    assert result["n_current"] == 20 and result["n_reference"] == 30


def test_drift_too_few_rows_is_handled(tmp_path, params_file, reference_csv):
    log = _write_log(tmp_path / "pred.jsonl", build_reference.synthetic_summaries(3, seed=1))
    reports = tmp_path / "reports"
    result = drift.run_drift(log, reference_csv, out_dir=reports, params_path=params_file)
    assert result["drift_detected"] is False
    assert result["n_current"] == 3
    assert "not enough rows" in result["reason"]
    assert (reports / "drift_report.html").is_file()

    missing = drift.run_drift(tmp_path / "nope.jsonl", reference_csv, out_dir=reports, params_path=params_file)
    assert missing["n_current"] == 0 and missing["drift_detected"] is False


def test_drift_cli(tmp_path, capsys, params_file, sample_log, reference_csv):
    reports = tmp_path / "reports"
    drift.main(["--current", str(sample_log), "--reference", str(reference_csv), "--out_dir", str(reports),
                "--params", str(params_file)])
    assert "Drift         : DETECTED" in capsys.readouterr().out
    assert json.loads((reports / "drift.json").read_text())["drift_detected"] is True


def test_html_failure_still_writes_drift_json(tmp_path, params_file, sample_log, reference_csv, monkeypatch):
    def broken_save_html(self, filename):
        raise FileNotFoundError("index.js")

    from evidently.core.report import Snapshot

    monkeypatch.setattr(Snapshot, "save_html", broken_save_html)
    reports = tmp_path / "reports"
    result = drift.run_drift(sample_log, reference_csv, out_dir=reports, params_path=params_file)
    assert result["drift_detected"] is True
    assert "index.js" in result["html_report_error"]
    assert json.loads((reports / "drift.json").read_text())["drift_detected"] is True
    assert "HTML report could not be rendered" in (reports / "drift_report.html").read_text()


def test_committed_reference_is_marked_synthetic():
    assert REFERENCE.read_text(encoding="utf-8").startswith("# SYNTHETIC")
    assert len(drift.load_reference(REFERENCE)) == 30
    rows = logger.read_predictions(SAMPLE_LOG)
    assert len(rows) == 20 and all(r["synthetic"] is True for r in rows)


def test_build_reference_from_summary_folder(tmp_path):
    runs = tmp_path / "outputs"
    runs.mkdir()
    for i in range(3):
        (runs / f"run{i}_annotated_summary.json").write_text(json.dumps({**SUMMARY, "frames_processed": 100 * (i + 1)}))
    out = tmp_path / "reference.csv"
    build_reference.main(["--source", str(runs), "--out", str(out)])
    df = drift.load_reference(out)
    assert list(df.columns) == list(DRIFT_FEATURES)
    assert df["guns_per_frame"].tolist() == pytest.approx([0.4, 0.2, 40 / 300], abs=1e-6)  # CSV keeps 6 decimals
    assert not out.read_text().startswith("#")


# ---------- retrain trigger ----------

def _drift_json(tmp_path, **overrides):
    data = {"drift_detected": False, "drift_share": 0.0, "drifted_features": [], "n_current": 50,
            "n_reference": 30, "n_errors": 0, "error_rate": 0.0}
    data.update(overrides)
    path = tmp_path / "drift.json"
    path.write_text(json.dumps(data))
    return path


def test_trigger_exit_codes(tmp_path, params_file):
    flag = tmp_path / "retrain_needed.json"

    assert retrain_trigger.run_trigger(_drift_json(tmp_path), params_file) == 0
    assert not flag.exists()

    drifted = _drift_json(tmp_path, drift_detected=True, drift_share=0.71, drifted_features=["guns_per_frame"])
    assert retrain_trigger.run_trigger(drifted, params_file) == 1
    written = json.loads(flag.read_text())
    assert written["retrain_needed"] is True and "data drift" in written["reasons"][0]

    assert retrain_trigger.run_trigger(_drift_json(tmp_path, error_rate=0.35, n_errors=20), params_file) == 1
    assert "error rate" in json.loads(flag.read_text())["reasons"][0]

    # too few rows: never retrain, and the stale flag file is removed
    few = _drift_json(tmp_path, drift_detected=True, drift_share=1.0, n_current=4)
    assert retrain_trigger.run_trigger(few, params_file) == 0
    assert not flag.exists()

    assert retrain_trigger.run_trigger(tmp_path / "missing.json", params_file) == 2


def test_trigger_cli_end_to_end(tmp_path, params_file, sample_log, reference_csv):
    reports = tmp_path / "reports"
    drift.run_drift(sample_log, reference_csv, out_dir=reports, params_path=params_file)
    with pytest.raises(SystemExit) as exc:
        retrain_trigger.main(["--drift", str(reports / "drift.json"), "--params", str(params_file)])
    assert exc.value.code == 1
    assert (reports / "retrain_needed.json").is_file()


def test_params_monitoring_section():
    params = drift.load_monitoring_params()
    assert set(params) >= {"min_rows", "drift_share_threshold", "max_error_rate"}
    assert params["min_rows"] >= 1 and 0 < params["drift_share_threshold"] <= 1
