"""Prometheus metrics for the Flask app.

    from monitoring.metrics import register_metrics_route, track_request, record_summary
    register_metrics_route(app)                 # GET /metrics
    @track_request("predict")                   # request count / latency / errors for a view
    record_summary(summary, latency_s, evidence_files)   # after a successful pipeline run

Metrics live in the default prometheus_client registry, which is per process. That matches the current
`gunicorn -w 1`; with more workers, prometheus_client's multiprocess mode would be needed.
"""

import functools
import time

from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, Counter, Gauge, Histogram, generate_latest

from monitoring.features import DETECTION_KEYS, count_getaway_alerts

# A video can take from seconds to the full 3600 s gunicorn timeout
LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600, 1200, 1800, 3600)

REQUESTS = Counter(
    "crimeguard_http_requests_total", "HTTP requests handled", ["endpoint", "status"]
)
REQUEST_LATENCY = Histogram(
    "crimeguard_http_request_duration_seconds", "HTTP request latency in seconds", ["endpoint", "status"],
    buckets=LATENCY_BUCKETS,
)
REQUEST_ERRORS = Counter(
    "crimeguard_http_request_errors_total", "HTTP requests that ended in a 4xx/5xx or an exception",
    ["endpoint", "status"],
)
PIPELINE_FAILURES = Counter(
    "crimeguard_pipeline_failures_total", "Pipeline runs that did not return results", ["status"]
)
VIDEOS_PROCESSED = Counter("crimeguard_videos_processed_total", "Videos processed successfully")
FRAMES_PROCESSED = Counter("crimeguard_frames_processed_total", "Video frames processed")
PIPELINE_LATENCY = Histogram(
    "crimeguard_pipeline_duration_seconds", "End-to-end pipeline time per video in seconds",
    buckets=LATENCY_BUCKETS,
)
PROCESSING_FPS = Gauge("crimeguard_processing_fps", "Processing speed of the last video (frames per second)")
DETECTIONS = Counter(
    "crimeguard_detections_total", "Detections summed over all frames, by class", ["class"]
)
THREAT_FRAMES = Counter("crimeguard_threat_frames_total", "Frames containing an armed person")
ARMED_PERSON_ALERTS = Counter(
    "crimeguard_armed_person_alerts_total", "Armed-person events: person-frames overlapping a gun (armed_persons)"
)
GETAWAY_VEHICLE_ALERTS = Counter(
    "crimeguard_getaway_vehicle_alerts_total", "Getaway-vehicle evidence events (getaway_frame*.jpg)"
)

for _cls in DETECTION_KEYS:  # export every class at 0 from the start so dashboards show all four
    DETECTIONS.labels(**{"class": _cls})


def _nonneg(value):
    try:
        return max(float(value), 0.0)
    except (TypeError, ValueError):
        return 0.0


def observe_request(endpoint, status, latency_s):
    status = str(status)
    REQUESTS.labels(endpoint, status).inc()
    REQUEST_LATENCY.labels(endpoint, status).observe(latency_s)
    if status.isdigit() and int(status) >= 400:
        REQUEST_ERRORS.labels(endpoint, status).inc()


def track_request(endpoint):
    """Decorator for a Flask view: counts the request, times it and counts 4xx/5xx/exceptions.

    Put it under @app.route(...) so Flask registers the wrapped function.
    """

    def decorator(view):
        @functools.wraps(view)
        def wrapper(*args, **kwargs):
            from flask import make_response
            from werkzeug.exceptions import HTTPException

            start = time.perf_counter()
            try:
                response = make_response(view(*args, **kwargs))
            except HTTPException as e:  # abort(404) etc.: record and let Flask render it
                observe_request(endpoint, e.code or 500, time.perf_counter() - start)
                raise
            except Exception:
                observe_request(endpoint, 500, time.perf_counter() - start)
                raise
            observe_request(endpoint, response.status_code, time.perf_counter() - start)
            return response

        return wrapper

    return decorator


def record_summary(summary, latency_s, evidence_files=None):
    """Update video, frame, FPS, detection and alert metrics from one main.py summary dict."""
    VIDEOS_PROCESSED.inc()
    PIPELINE_LATENCY.observe(_nonneg(latency_s))
    FRAMES_PROCESSED.inc(_nonneg(summary.get("frames_processed")))
    if "processing_fps" in summary:
        PROCESSING_FPS.set(_nonneg(summary["processing_fps"]))
    for cls, key in DETECTION_KEYS.items():
        DETECTIONS.labels(**{"class": cls}).inc(_nonneg(summary.get(key)))
    THREAT_FRAMES.inc(_nonneg(summary.get("threat_frames")))
    ARMED_PERSON_ALERTS.inc(_nonneg(summary.get("armed_persons")))
    GETAWAY_VEHICLE_ALERTS.inc(count_getaway_alerts(summary, evidence_files))


def record_pipeline_failure(status_code):
    """Count a pipeline run that failed (503 models missing, 504 timeout, 500 error)."""
    PIPELINE_FAILURES.labels(str(status_code)).inc()


def register_metrics_route(flask_app, path="/metrics", registry=REGISTRY):
    """Add GET <path> returning all metrics in the Prometheus text format."""

    def prometheus_metrics():
        return generate_latest(registry), 200, {"Content-Type": CONTENT_TYPE_LATEST}

    flask_app.add_url_rule(path, endpoint="prometheus_metrics", view_func=prometheus_metrics, methods=["GET"])
    return flask_app
