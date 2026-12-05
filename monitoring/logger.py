"""Append one JSON line per processed video to the prediction log.

Path: $PREDICTION_LOG, default logs/predictions.jsonl. Only the run id, timing and numeric summary fields
are written: never frames, images, video bytes, file names or anything from the upload itself.
"""

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

from monitoring.features import DETECTION_KEYS, SUMMARY_FIELDS, count_getaway_alerts

DEFAULT_LOG_PATH = "logs/predictions.jsonl"


def prediction_log_path(path=None):
    return Path(path or os.environ.get("PREDICTION_LOG") or DEFAULT_LOG_PATH)


def _clean_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return value


def _append(record, path):
    log_path = prediction_log_path(path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, separators=(",", ":")) + "\n")
    return log_path


def build_record(summary, run_id, latency_s, evidence_files=None):
    """The log line for one successful run (a dict), without writing it."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_id": str(run_id),
        "status": "ok",
        "latency_s": round(float(latency_s), 3),
    }
    for key in SUMMARY_FIELDS:
        record[key] = _clean_number(summary.get(key))
    record["detections"] = {cls: _clean_number(summary.get(key)) for cls, key in DETECTION_KEYS.items()}
    record["alerts"] = {
        "armed_person": _clean_number(summary.get("armed_persons")),
        "getaway_vehicle": count_getaway_alerts(summary, evidence_files),
    }
    return record


def log_prediction(summary, run_id, latency_s, evidence_files=None, path=None):
    """Append the record for a successful run; returns the log file path."""
    return _append(build_record(summary, run_id, latency_s, evidence_files), path)


def log_failure(status_code, latency_s, run_id=None, path=None):
    """Append a failed run (no detections) so the retrain trigger can compute an error rate."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_id": str(run_id) if run_id else None,
        "status": "error",
        "status_code": int(status_code),
        "latency_s": round(float(latency_s), 3),
    }
    return _append(record, path)


def read_predictions(path=None):
    """All JSON lines in the log, oldest first. Blank or corrupt lines are skipped."""
    log_path = prediction_log_path(path)
    if not log_path.is_file():
        return []
    rows = []
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows
