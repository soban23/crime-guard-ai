import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

from flask import (
    Flask,
    abort,
    flash,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
EVIDENCE_DIR = BASE_DIR / "evidence"
MODEL_DIR = BASE_DIR / "models"

ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv"}
MAX_UPLOAD_SIZE = 500 * 1024 * 1024  # 500 MB

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "development-secret-change-me")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE

# Ensure runtime directories exist.
for directory in (UPLOAD_DIR, OUTPUT_DIR, EVIDENCE_DIR):
    directory.mkdir(parents=True, exist_ok=True)


def allowed_file(filename):
    """Check whether the uploaded file has an allowed video extension."""
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    """Validate and save an uploaded video."""
    if "video" not in request.files:
        flash("Please select a video to upload.", "error")
        return redirect(url_for("index"))

    file = request.files["video"]

    if not file or file.filename == "":
        flash("No video was selected.", "error")
        return redirect(url_for("index"))

    if not allowed_file(file.filename):
        flash("Unsupported format. Upload MP4, AVI, MOV, or MKV.", "error")
        return redirect(url_for("index"))

    original_name = secure_filename(file.filename)

    if not original_name:
        flash("Invalid filename.", "error")
        return redirect(url_for("index"))

    # Generate a unique server-side filename to prevent collisions.
    extension = original_name.rsplit(".", 1)[1].lower()
    stored_name = f"{uuid.uuid4().hex}.{extension}"
    destination = UPLOAD_DIR / stored_name

    file.save(destination)

    session["uploaded_video"] = stored_name
    session["original_filename"] = original_name
    session.pop("results_file", None)

    return redirect(url_for("process"))


@app.route("/process", methods=["GET"])
def process():
    """Show the processing screen for the uploaded video."""
    if not session.get("uploaded_video"):
        flash("Upload a video before starting analysis.", "error")
        return redirect(url_for("index"))

    return render_template(
        "processing.html",
        filename=session.get("original_filename", "Uploaded video"),
    )


@app.route("/run", methods=["POST"])
def run():
    """Execute the real video-analysis pipeline as a subprocess."""
    uploaded_video = session.get("uploaded_video")

    if not uploaded_video:
        flash("No uploaded video found. Please upload a video first.", "error")
        return redirect(url_for("index"))

    input_path = UPLOAD_DIR / uploaded_video

    if not input_path.is_file():
        session.pop("uploaded_video", None)
        flash("Uploaded video is missing. Please upload it again.", "error")
        return redirect(url_for("index"))

    required_models = [
        "best.pt",
        "vehicle_detection.pt",
        "license_plate.pt",
        "yolov8n.pt",
    ]
    missing_models = [
        name for name in required_models
        if not (MODEL_DIR / name).is_file()
    ]

    if missing_models:
        flash(
            "AI models are not available. Retrieve the model files using DVC "
            "before running real analysis. Missing: " + ", ".join(missing_models),
            "error",
        )
        return redirect(url_for("process"))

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
        flash("Video analysis timed out after one hour.", "error")
        return redirect(url_for("process"))

    if completed.returncode != 0:
        error_detail = (completed.stderr or completed.stdout or "Unknown error")[-1500:]
        app.logger.error("Pipeline failed: %s", error_detail)
        flash("Video analysis failed. Check the application logs for details.", "error")
        return redirect(url_for("process"))

    if not summary_path.is_file() or not output_video_path.is_file():
        app.logger.error("Pipeline completed without producing its expected files.")
        flash("Analysis did not produce the expected video and summary files.", "error")
        return redirect(url_for("process"))

    try:
        with summary_path.open("r", encoding="utf-8") as result_file:
            json.load(result_file)
    except (json.JSONDecodeError, OSError):
        app.logger.exception("Pipeline generated an invalid summary.")
        flash("The analysis summary could not be read.", "error")
        return redirect(url_for("process"))

    session["results_file"] = summary_name
    session["output_video"] = output_video_name
    session["evidence_run_id"] = run_id

    return redirect(url_for("results"))


@app.route("/results", methods=["GET"])
def results():
    """Display real pipeline statistics, annotated video, and evidence."""
    results_name = session.get("results_file")
    output_video = session.get("output_video")
    evidence_run_id = session.get("evidence_run_id")

    if not results_name or not output_video or not evidence_run_id:
        flash("No results available. Run an analysis first.", "error")
        return redirect(url_for("index"))

    results_path = OUTPUT_DIR / results_name

    if not results_path.is_file():
        flash("Results file not found.", "error")
        return redirect(url_for("index"))

    with results_path.open("r", encoding="utf-8") as result_file:
        data = json.load(result_file)

    evidence_path = EVIDENCE_DIR / evidence_run_id
    evidence_images = sorted(
        image.name for image in evidence_path.glob("*.jpg")
    ) if evidence_path.is_dir() else []

    data["mode"] = "REAL PIPELINE RESULTS"
    data["video"] = session.get("original_filename", "Uploaded video")
    data["output_video"] = output_video
    data["evidence_images"] = evidence_images

    return render_template("results.html", results=data)


@app.route("/outputs/<path:filename>", methods=["GET"])
def output_file(filename):
    """Serve generated output video for browser playback."""
    return send_from_directory(
        OUTPUT_DIR,
        filename,
        as_attachment=False,
    )


@app.route("/evidence/<run_id>/<path:filename>", methods=["GET"])
def evidence_file(run_id, filename):
    """Serve evidence belonging to the current analysis session."""
    if run_id != session.get("evidence_run_id"):
        abort(404)

    return send_from_directory(
        EVIDENCE_DIR / run_id,
        filename,
        as_attachment=False,
    )


@app.route("/download/<path:filename>", methods=["GET"])
def download(filename):
    """Download a generated output file."""
    return send_from_directory(
        OUTPUT_DIR,
        filename,
        as_attachment=True,
    )


@app.route("/exit", methods=["POST"])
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
def health():
    """Report application and model-file readiness."""
    required_models = [
        "best.pt",
        "vehicle_detection.pt",
        "license_plate.pt",
        "yolov8n.pt",
    ]

    missing_models = [
        name for name in required_models
        if not (MODEL_DIR / name).is_file()
    ]

    return {
        "status": "ok",
        "application": "running",
        "model_files_available": len(missing_models) == 0,
        "missing_models": missing_models,
        "mode": "mock" if missing_models else "real-models-available",
    }


@app.errorhandler(413)
def file_too_large(error):
    flash("File is too large. Maximum upload size is 500 MB.", "error")
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
