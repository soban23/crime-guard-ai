import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

from flask import (
    Flask,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from monitoring.logger import log_failure, log_prediction
from monitoring.metrics import (
    record_pipeline_failure,
    record_summary,
    register_metrics_route,
    track_request,
)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
EVIDENCE_DIR = BASE_DIR / "evidence"
MODEL_DIR = BASE_DIR / "models"

ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv"}
MAX_UPLOAD_SIZE = 500 * 1024 * 1024

REQUIRED_MODELS = [
    "best.pt",
    "vehicle_detection.pt",
    "license_plate.pt",
    "yolov8n.pt",
]

app = Flask(__name__)
app.secret_key = os.environ.get(
    "FLASK_SECRET_KEY",
    "development-secret-change-me",
)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE

register_metrics_route(app)

for directory in (UPLOAD_DIR, OUTPUT_DIR, EVIDENCE_DIR):
    directory.mkdir(parents=True, exist_ok=True)


def allowed_file(filename):
    """Check whether the uploaded file has an allowed video extension."""
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def save_uploaded_video(file):
    """
    Validate and save an uploaded video.

    Returns:
        (saved_file_information, error_message)
    """
    if file is None or not file.filename:
        return None, "No video file was provided."

    if not allowed_file(file.filename):
        return None, "Unsupported format. Upload MP4, AVI, MOV, or MKV."

    original_name = secure_filename(file.filename)

    if not original_name:
        return None, "Invalid filename."

    extension = original_name.rsplit(".", 1)[1].lower()
    stored_name = f"{uuid.uuid4().hex}.{extension}"

    file.save(UPLOAD_DIR / stored_name)

    return {
        "stored_name": stored_name,
        "original_name": original_name,
    }, None


def missing_model_files():
    """Return the required model files that are not available."""
    return [
        name
        for name in REQUIRED_MODELS
        if not (MODEL_DIR / name).is_file()
    ]


def _execute_pipeline(input_path):
    """
    Execute the video-analysis pipeline.

    Returns:
        (response_payload, HTTP_status_code)
    """
    missing = missing_model_files()

    if missing:
        return {
            "error": (
                "Required AI model files are missing: "
                + ", ".join(missing)
            )
        }, 503

    run_id = uuid.uuid4().hex

    output_video_name = f"{run_id}_annotated.mp4"
    output_video_path = OUTPUT_DIR / output_video_name

    summary_name = f"{run_id}_annotated_summary.json"
    summary_path = OUTPUT_DIR / summary_name

    evidence_path = EVIDENCE_DIR / run_id
    evidence_path.mkdir(parents=True, exist_ok=True)

    pipeline_env = os.environ.copy()
    pipeline_env.update({
        "INPUT_VIDEO": str(input_path.resolve()),
        "OUTPUT_VIDEO": str(output_video_path.resolve()),
        "EVIDENCE_DIR": str(evidence_path.resolve()),
    })

    try:
        completed = subprocess.run(
            [sys.executable, str(BASE_DIR / "main.py")],
            cwd=str(BASE_DIR),
            env=pipeline_env,
            capture_output=True,
            text=True,
            timeout=3600,
            check=False,
        )

    except subprocess.TimeoutExpired:
        app.logger.error(
            "Pipeline timed out for run %s.",
            run_id,
        )
        return {
            "error": "Video analysis timed out."
        }, 504

    except Exception:
        app.logger.exception(
            "Could not execute pipeline for run %s.",
            run_id,
        )
        return {
            "error": "Could not execute the video-analysis pipeline."
        }, 500

    if completed.returncode != 0:
        error_detail = (
            completed.stderr
            or completed.stdout
            or "Unknown pipeline error"
        )[-1500:]

        app.logger.error(
            "Pipeline failed for run %s: %s",
            run_id,
            error_detail,
        )

        return {
            "error": "Video analysis failed. Check application logs."
        }, 500

    if not summary_path.is_file() or not output_video_path.is_file():
        app.logger.error(
            "Pipeline run %s did not produce expected output files.",
            run_id,
        )

        return {
            "error": (
                "Analysis did not produce the expected "
                "video and summary files."
            )
        }, 500

    try:
        with summary_path.open("r", encoding="utf-8") as result_file:
            summary = json.load(result_file)

    except (json.JSONDecodeError, OSError):
        app.logger.exception(
            "Pipeline run %s generated an invalid summary.",
            run_id,
        )

        return {
            "error": "The analysis summary could not be read."
        }, 500

    evidence_urls = [
        url_for(
            "evidence_file",
            run_id=run_id,
            filename=image.name,
        )
        for image in sorted(evidence_path.glob("*.jpg"))
    ]

    return {
        "run_id": run_id,
        "summary": summary,
        "output_video": url_for(
            "output_file",
            filename=output_video_name,
        ),
        "evidence": evidence_urls,
    }, 200


def execute_pipeline(input_path):
    """
    Run the pipeline, then update metrics and the prediction log.

    Monitoring never breaks a request: its errors are only logged.
    """
    start = time.perf_counter()
    payload, status_code = _execute_pipeline(input_path)
    latency = time.perf_counter() - start

    try:
        if status_code == 200:
            evidence = [Path(url).name for url in payload["evidence"]]
            record_summary(payload["summary"], latency, evidence)
            log_prediction(
                payload["summary"],
                payload["run_id"],
                latency,
                evidence,
            )
        else:
            record_pipeline_failure(status_code)
            log_failure(status_code, latency)
    except Exception:
        app.logger.exception("Monitoring update failed.")

    return payload, status_code


@app.route("/", methods=["GET"])
@track_request("index")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
@track_request("upload")
def upload():
    """Validate and save a video for the browser workflow."""

    if "video" not in request.files:
        flash("Please select a video to upload.", "error")
        return redirect(url_for("index"))

    saved, error = save_uploaded_video(request.files["video"])

    if error:
        flash(error, "error")
        return redirect(url_for("index"))

    session["uploaded_video"] = saved["stored_name"]
    session["original_filename"] = saved["original_name"]

    session.pop("results_file", None)
    session.pop("output_video", None)
    session.pop("evidence_run_id", None)

    return redirect(url_for("process"))


@app.route("/predict", methods=["POST"])
@track_request("predict")
def predict():
    """
    API endpoint for video analysis.

    Expects multipart/form-data with a file field named 'video'.
    """

    # 1. Check that the video field exists.
    if "video" not in request.files:
        return jsonify({
            "error": "Missing multipart file field 'video'."
        }), 400

    video_file = request.files["video"]

    # 2. Validate filename and extension before checking models.
    if not video_file.filename:
        return jsonify({
            "error": "No video file was provided."
        }), 400

    if not allowed_file(video_file.filename):
        return jsonify({
            "error": "Unsupported format. Upload MP4, AVI, MOV, or MKV."
        }), 400

    # 3. Check model availability.
    missing = missing_model_files()

    if missing:
        return jsonify({
            "error": (
                "Required AI model files are missing: "
                + ", ".join(missing)
            )
        }), 503

    # 4. Save the video after validation.
    saved, error = save_uploaded_video(video_file)

    if error:
        return jsonify({
            "error": error
        }), 400

    input_path = UPLOAD_DIR / saved["stored_name"]

    # 5. Execute the shared pipeline.
    payload, status_code = execute_pipeline(input_path)

    return jsonify(payload), status_code


@app.route("/process", methods=["GET"])
@track_request("process")
def process():
    """Show the processing screen for the uploaded video."""

    if not session.get("uploaded_video"):
        flash(
            "Upload a video before starting analysis.",
            "error",
        )
        return redirect(url_for("index"))

    return render_template(
        "processing.html",
        filename=session.get(
            "original_filename",
            "Uploaded video",
        ),
    )


@app.route("/run", methods=["POST"])
@track_request("run")
def run():
    """Run the shared pipeline helper for the browser workflow."""

    uploaded_video = session.get("uploaded_video")

    if not uploaded_video:
        flash(
            "No uploaded video found. Please upload a video first.",
            "error",
        )
        return redirect(url_for("index"))

    input_path = UPLOAD_DIR / uploaded_video

    if not input_path.is_file():
        session.pop("uploaded_video", None)

        flash(
            "Uploaded video is missing. Please upload it again.",
            "error",
        )
        return redirect(url_for("index"))

    payload, status_code = execute_pipeline(input_path)

    if status_code != 200:
        flash(payload["error"], "error")
        return redirect(url_for("process"))

    run_id = payload["run_id"]

    output_video_name = Path(
        payload["output_video"]
    ).name

    summary_name = f"{run_id}_annotated_summary.json"

    session["results_file"] = summary_name
    session["output_video"] = output_video_name
    session["evidence_run_id"] = run_id

    return redirect(url_for("results"))


@app.route("/results", methods=["GET"])
@track_request("results")
def results():
    """Display real pipeline statistics, annotated video, and evidence."""

    results_name = session.get("results_file")
    output_video = session.get("output_video")
    evidence_run_id = session.get("evidence_run_id")

    if not results_name or not output_video or not evidence_run_id:
        flash(
            "No results available. Run an analysis first.",
            "error",
        )
        return redirect(url_for("index"))

    results_path = OUTPUT_DIR / results_name

    if not results_path.is_file():
        flash("Results file not found.", "error")
        return redirect(url_for("index"))

    with results_path.open("r", encoding="utf-8") as result_file:
        data = json.load(result_file)

    evidence_path = EVIDENCE_DIR / evidence_run_id

    evidence_images = (
        sorted(
            image.name
            for image in evidence_path.glob("*.jpg")
        )
        if evidence_path.is_dir()
        else []
    )

    data["mode"] = "REAL PIPELINE RESULTS"
    data["video"] = session.get(
        "original_filename",
        "Uploaded video",
    )
    data["output_video"] = output_video
    data["evidence_images"] = evidence_images

    return render_template(
        "results.html",
        results=data,
    )


@app.route("/outputs/<path:filename>", methods=["GET"])
@track_request("output_file")
def output_file(filename):
    """Serve generated output video for browser playback."""

    return send_from_directory(
        OUTPUT_DIR,
        filename,
        as_attachment=False,
    )


@app.route("/evidence/<run_id>/<path:filename>", methods=["GET"])
@track_request("evidence_file")
def evidence_file(run_id, filename):
    """Serve evidence belonging to a valid analysis run."""

    # Validate the UUID-style run ID.
    if (
        len(run_id) != 32
        or any(char not in "0123456789abcdef" for char in run_id)
    ):
        abort(404)

    evidence_directory = EVIDENCE_DIR / run_id

    if not evidence_directory.is_dir():
        abort(404)

    return send_from_directory(
        evidence_directory,
        filename,
        as_attachment=False,
    )


@app.route("/download/<path:filename>", methods=["GET"])
@track_request("download")
def download(filename):
    """Download a generated output file."""

    return send_from_directory(
        OUTPUT_DIR,
        filename,
        as_attachment=True,
    )


@app.route("/exit", methods=["POST"])
@track_request("exit")
def exit_app():
    """Clear runtime files and reset the current session."""

    for directory in (UPLOAD_DIR, OUTPUT_DIR, EVIDENCE_DIR):
        for item in directory.iterdir():

            if item.is_file() or item.is_symlink():
                item.unlink()

            elif item.is_dir():
                shutil.rmtree(item)

    session.clear()

    flash("Session files cleared.", "success")

    return redirect(url_for("index"))


@app.route("/health", methods=["GET"])
@track_request("health")
def health():
    """
    Return healthy only when all required model files are available.
    """

    missing = missing_model_files()

    if missing:
        return jsonify({
            "status": "degraded",
            "application": "running",
            "model_files_available": False,
            "missing_models": missing,
        }), 503

    return jsonify({
        "status": "ok",
        "application": "running",
        "model_files_available": True,
        "missing_models": [],
    }), 200


@app.errorhandler(RequestEntityTooLarge)
def file_too_large(error):
    """Return the API's required 400 response for oversized videos."""

    message = (
        "File is too large. Maximum upload size is 500 MB."
    )

    if request.path == "/predict":
        return jsonify({
            "error": message
        }), 400

    flash(message, "error")

    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
    )
