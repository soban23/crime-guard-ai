
import io
import json
import subprocess
from pathlib import Path

import pytest

import app as crime_app


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Create an isolated Flask test client."""
    upload_dir = tmp_path / "uploads"
    output_dir = tmp_path / "outputs"
    evidence_dir = tmp_path / "evidence"
    model_dir = tmp_path / "models"

    for directory in (upload_dir, output_dir, evidence_dir, model_dir):
        directory.mkdir()

    monkeypatch.setattr(crime_app, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(crime_app, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(crime_app, "EVIDENCE_DIR", evidence_dir)
    monkeypatch.setattr(crime_app, "MODEL_DIR", model_dir)
    # Keep the prediction log out of the repo's logs/ folder.
    monkeypatch.setenv("PREDICTION_LOG", str(tmp_path / "logs" / "predictions.jsonl"))

    crime_app.app.config.update(
        TESTING=True,
        SECRET_KEY="test-secret",
    )

    with crime_app.app.test_client() as test_client:
        yield test_client


def upload_video(client):
    """Upload a small test video and return its stored filename."""
    response = client.post(
        "/upload",
        data={"video": (io.BytesIO(b"test video"), "sample.mp4")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 302

    with client.session_transaction() as session:
        return session["uploaded_video"]


def create_fake_models():
    """Create placeholder model files for route tests."""
    for name in crime_app.REQUIRED_MODELS:
        (crime_app.MODEL_DIR / name).write_bytes(b"test model")


def fake_successful_pipeline(command, **kwargs):
    """Simulate main.py producing its output files."""
    env = kwargs["env"]

    output_path = Path(env["OUTPUT_VIDEO"])
    evidence_path = Path(env["EVIDENCE_DIR"])

    output_path.write_bytes(b"fake annotated mp4")
    evidence_path.mkdir(parents=True, exist_ok=True)
    (evidence_path / "person_frame1.jpg").write_bytes(b"fake jpg")

    stats = {
        "persons_detected": 3,
        "guns_detected": 1,
        "vehicles_detected": 2,
        "plates_detected": 1,
        "armed_persons": 1,
        "evidence_saved": 1,
        "threat_frames": 4,
        "frames_processed": 100,
        "fps_input": 25,
        "resolution": "1280x720",
        "processing_seconds": 4.5,
        "processing_fps": 22.22,
        "output_codec": "h264",
    }

    summary_path = output_path.with_name(
        f"{output_path.stem}_summary.json"
    )
    summary_path.write_text(json.dumps(stats), encoding="utf-8")

    return subprocess.CompletedProcess(
        args=command,
        returncode=0,
        stdout="Pipeline completed",
        stderr="",
    )


def test_homepage_loads(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"CRIME GUARD" in response.data


# HEALTH TESTS

def test_health_returns_degraded_when_models_missing(client):
    response = client.get("/health")

    assert response.status_code == 503
    assert response.json["status"] == "degraded"
    assert response.json["model_files_available"] is False
    assert len(response.json["missing_models"]) == 4
    assert "mode" not in response.json


def test_health_returns_ok_when_all_models_exist(client):
    create_fake_models()

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json["status"] == "ok"
    assert response.json["model_files_available"] is True
    assert response.json["missing_models"] == []
    assert "mode" not in response.json


# UPLOAD TESTS

def test_upload_rejects_invalid_extension(client):
    response = client.post(
        "/upload",
        data={"video": (io.BytesIO(b"test"), "document.txt")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert b"Unsupported format" in response.data


def test_upload_rejects_missing_file(client):
    response = client.post(
        "/upload",
        data={},
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert b"Please select a video" in response.data


def test_upload_accepts_mp4(client):
    response = client.post(
        "/upload",
        data={"video": (io.BytesIO(b"test video"), "sample.mp4")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 302

    with client.session_transaction() as session:
        uploaded_video = session["uploaded_video"]
        assert session["original_filename"] == "sample.mp4"

    assert (crime_app.UPLOAD_DIR / uploaded_video).is_file()


# PREDICT API TESTS

def test_predict_rejects_missing_video(client):
    response = client.post("/predict", data={})

    assert response.status_code == 400
    assert "error" in response.json


def test_predict_rejects_invalid_extension(client):
    response = client.post(
        "/predict",
        data={
            "video": (
                io.BytesIO(b"not a video"),
                "document.txt",
            )
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 400
    assert "Unsupported format" in response.json["error"]


def test_predict_returns_503_when_models_missing(client, monkeypatch):
    def should_not_run(*args, **kwargs):
        pytest.fail("Pipeline must not run when models are missing")

    monkeypatch.setattr(crime_app.subprocess, "run", should_not_run)

    response = client.post(
        "/predict",
        data={
            "video": (
                io.BytesIO(b"test video"),
                "sample.mp4",
            )
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 503
    assert "error" in response.json
    assert "best.pt" in response.json["error"]

    # A missing-model response must not leave an uploaded file behind.
    assert list(crime_app.UPLOAD_DIR.iterdir()) == []


def test_predict_returns_successful_json(client, monkeypatch):
    create_fake_models()

    monkeypatch.setattr(
        crime_app.subprocess,
        "run",
        fake_successful_pipeline,
    )

    response = client.post(
        "/predict",
        data={
            "video": (
                io.BytesIO(b"test video"),
                "sample.mp4",
            )
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 200

    data = response.json

    assert set(data.keys()) == {
        "run_id",
        "summary",
        "output_video",
        "evidence",
    }

    assert data["run_id"]
    assert data["summary"]["persons_detected"] == 3
    assert data["summary"]["guns_detected"] == 1
    assert data["output_video"].startswith("/outputs/")
    assert len(data["evidence"]) == 1
    assert data["evidence"][0].startswith("/evidence/")

    # Verify that an API client can actually fetch returned evidence.
    evidence_response = client.get(data["evidence"][0])

    assert evidence_response.status_code == 200
    assert evidence_response.data == b"fake jpg"


def test_predict_returns_500_when_pipeline_fails(client, monkeypatch):
    create_fake_models()

    def failed_pipeline(command, **kwargs):
        return subprocess.CompletedProcess(
            args=command,
            returncode=1,
            stdout="",
            stderr="Simulated pipeline error",
        )

    monkeypatch.setattr(
        crime_app.subprocess,
        "run",
        failed_pipeline,
    )

    response = client.post(
        "/predict",
        data={
            "video": (
                io.BytesIO(b"test video"),
                "sample.mp4",
            )
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 500
    assert "error" in response.json
    assert "Video analysis failed" in response.json["error"]


def test_predict_returns_504_on_timeout(client, monkeypatch):
    create_fake_models()

    def timeout_pipeline(*args, **kwargs):
        raise subprocess.TimeoutExpired(
            cmd=args[0],
            timeout=3600,
        )

    monkeypatch.setattr(
        crime_app.subprocess,
        "run",
        timeout_pipeline,
    )

    response = client.post(
        "/predict",
        data={
            "video": (
                io.BytesIO(b"test video"),
                "sample.mp4",
            )
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 504
    assert "error" in response.json
    assert "timed out" in response.json["error"]


# BROWSER WORKFLOW TESTS

def test_process_requires_upload(client):
    response = client.get("/process", follow_redirects=True)

    assert response.status_code == 200
    assert b"Upload a video before starting analysis" in response.data


def test_run_rejects_missing_models(client, monkeypatch):
    upload_video(client)

    def should_not_run(*args, **kwargs):
        pytest.fail("Pipeline must not run when model files are missing")

    monkeypatch.setattr(
        crime_app.subprocess,
        "run",
        should_not_run,
    )

    response = client.post("/run", follow_redirects=True)

    assert response.status_code == 200
    assert b"Required AI model files are missing" in response.data


def test_real_pipeline_analysis_and_results(client, monkeypatch):
    upload_video(client)
    create_fake_models()

    calls = []

    def fake_pipeline(command, **kwargs):
        calls.append((command, kwargs))
        return fake_successful_pipeline(command, **kwargs)

    monkeypatch.setattr(
        crime_app.subprocess,
        "run",
        fake_pipeline,
    )

    response = client.post("/run")

    assert response.status_code == 302
    assert len(calls) == 1

    command, kwargs = calls[0]

    assert command[0] == crime_app.sys.executable
    assert command[1].endswith("main.py")
    assert kwargs["cwd"] == str(crime_app.BASE_DIR)
    assert kwargs["env"]["INPUT_VIDEO"].endswith(".mp4")
    assert kwargs["env"]["OUTPUT_VIDEO"].endswith("_annotated.mp4")
    assert kwargs["env"]["EVIDENCE_DIR"]

    response = client.get("/results")

    assert response.status_code == 200
    assert b"REAL PIPELINE RESULTS" in response.data
    assert b"Persons Detected" in response.data
    assert b"3" in response.data
    assert b"Annotated Video" in response.data
    assert b"person_frame1.jpg" in response.data

    with client.session_transaction() as session:
        results_file = session["results_file"]
        output_video = session["output_video"]

    report = crime_app.OUTPUT_DIR / results_file
    assert report.is_file()

    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["persons_detected"] == 3
    assert data["guns_detected"] == 1

    assert (crime_app.OUTPUT_DIR / output_video).is_file()


def test_pipeline_failure_does_not_create_results(client, monkeypatch):
    upload_video(client)
    create_fake_models()

    def failed_pipeline(command, **kwargs):
        return subprocess.CompletedProcess(
            args=command,
            returncode=1,
            stdout="",
            stderr="Simulated pipeline error",
        )

    monkeypatch.setattr(
        crime_app.subprocess,
        "run",
        failed_pipeline,
    )

    response = client.post("/run", follow_redirects=True)

    assert response.status_code == 200
    assert b"Video analysis failed" in response.data

    with client.session_transaction() as session:
        assert "results_file" not in session


def test_pipeline_timeout(client, monkeypatch):
    upload_video(client)
    create_fake_models()

    def timeout_pipeline(*args, **kwargs):
        raise subprocess.TimeoutExpired(
            cmd=args[0],
            timeout=3600,
        )

    monkeypatch.setattr(
        crime_app.subprocess,
        "run",
        timeout_pipeline,
    )

    response = client.post("/run", follow_redirects=True)

    assert response.status_code == 200
    assert b"timed out" in response.data


def test_results_require_completed_analysis(client):
    response = client.get("/results", follow_redirects=True)

    assert response.status_code == 200
    assert b"No results available" in response.data


def test_download_report(client, monkeypatch):
    upload_video(client)
    create_fake_models()

    monkeypatch.setattr(
        crime_app.subprocess,
        "run",
        fake_successful_pipeline,
    )

    client.post("/run")

    with client.session_transaction() as session:
        results_file = session["results_file"]

    response = client.get(f"/download/{results_file}")

    assert response.status_code == 200
    assert b"persons_detected" in response.data


def test_annotated_video_route(client, monkeypatch):
    upload_video(client)
    create_fake_models()

    monkeypatch.setattr(
        crime_app.subprocess,
        "run",
        fake_successful_pipeline,
    )

    client.post("/run")

    with client.session_transaction() as session:
        output_video = session["output_video"]

    response = client.get(f"/outputs/{output_video}")

    assert response.status_code == 200
    assert response.data == b"fake annotated mp4"


def test_evidence_route(client, monkeypatch):
    upload_video(client)
    create_fake_models()

    monkeypatch.setattr(
        crime_app.subprocess,
        "run",
        fake_successful_pipeline,
    )

    client.post("/run")

    with client.session_transaction() as session:
        run_id = session["evidence_run_id"]

    response = client.get(
        f"/evidence/{run_id}/person_frame1.jpg"
    )

    assert response.status_code == 200
    assert response.data == b"fake jpg"


def test_evidence_route_rejects_another_run(client):
    response = client.get("/evidence/another-run/image.jpg")
    assert response.status_code == 404


def test_exit_clears_session_and_runtime_files(client, monkeypatch):
    upload_video(client)
    create_fake_models()

    monkeypatch.setattr(
        crime_app.subprocess,
        "run",
        fake_successful_pipeline,
    )

    client.post("/run")

    response = client.post("/exit")
    assert response.status_code == 302

    with client.session_transaction() as session:
        assert "uploaded_video" not in session
        assert "results_file" not in session

    assert list(crime_app.UPLOAD_DIR.iterdir()) == []
    assert list(crime_app.OUTPUT_DIR.iterdir()) == []
    assert list(crime_app.EVIDENCE_DIR.iterdir()) == []


# ---------- monitoring (monitoring/ package wired into app.py) ----------

def metric(name, **labels):
    from prometheus_client import REGISTRY

    return REGISTRY.get_sample_value(name, labels) or 0.0


def post_sample_video(client):
    return client.post(
        "/predict",
        data={"video": (io.BytesIO(b"test video"), "sample.mp4")},
        content_type="multipart/form-data",
    )


def read_prediction_log():
    from monitoring.logger import read_predictions

    return read_predictions()


def test_metrics_route_on_real_app(client):
    client.get("/health")
    response = client.get("/metrics")

    assert response.status_code == 200
    assert response.content_type.startswith("text/plain")
    body = response.get_data(as_text=True)
    assert "crimeguard_videos_processed_total" in body
    assert 'crimeguard_detections_total{class="gun"}' in body


def test_successful_predict_logs_and_updates_metrics(client, monkeypatch):
    create_fake_models()
    monkeypatch.setattr(crime_app.subprocess, "run", fake_successful_pipeline)

    before = {
        "requests": metric("crimeguard_http_requests_total", endpoint="predict", status="200"),
        "videos": metric("crimeguard_videos_processed_total"),
        "frames": metric("crimeguard_frames_processed_total"),
        "guns": metric("crimeguard_detections_total", **{"class": "gun"}),
        "armed": metric("crimeguard_armed_person_alerts_total"),
    }

    response = post_sample_video(client)
    assert response.status_code == 200

    rows = read_prediction_log()
    assert len(rows) == 1
    assert rows[0]["run_id"] == response.json["run_id"]
    assert rows[0]["status"] == "ok"
    assert rows[0]["frames_processed"] == 100
    assert rows[0]["detections"]["gun"] == 1

    assert metric("crimeguard_http_requests_total", endpoint="predict", status="200") == before["requests"] + 1
    assert metric("crimeguard_videos_processed_total") == before["videos"] + 1
    assert metric("crimeguard_frames_processed_total") == before["frames"] + 100
    assert metric("crimeguard_detections_total", **{"class": "gun"}) == before["guns"] + 1
    assert metric("crimeguard_armed_person_alerts_total") == before["armed"] + 1


def test_pipeline_timeout_is_logged_as_failure(client, monkeypatch):
    create_fake_models()

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="main.py", timeout=3600)

    monkeypatch.setattr(crime_app.subprocess, "run", timeout)
    failures_before = metric("crimeguard_pipeline_failures_total", status="504")
    errors_before = metric("crimeguard_http_request_errors_total", endpoint="predict", status="504")

    assert post_sample_video(client).status_code == 504

    rows = read_prediction_log()
    assert [(r["status"], r["status_code"]) for r in rows] == [("error", 504)]
    assert metric("crimeguard_pipeline_failures_total", status="504") == failures_before + 1
    assert metric("crimeguard_http_request_errors_total", endpoint="predict", status="504") == errors_before + 1


def test_monitoring_error_does_not_fail_request(client, monkeypatch):
    create_fake_models()
    monkeypatch.setattr(crime_app.subprocess, "run", fake_successful_pipeline)

    def broken_log(*args, **kwargs):
        raise OSError("log volume not writable")

    monkeypatch.setattr(crime_app, "log_prediction", broken_log)

    response = post_sample_video(client)
    assert response.status_code == 200
    assert response.json["summary"]["guns_detected"] == 1
