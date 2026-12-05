"""Field names shared by metrics, the prediction log and drift checks.

The detection keys are the ones main.py writes to <output>_summary.json. main.py has no getaway-vehicle
counter, so getaway alerts are counted from evidence file names (getaway_frame<N>_v<i>.jpg) unless a
summary ever carries a "getaway_vehicles" key.
"""

from pathlib import Path

# Prometheus class label -> key in main.py's summary JSON
DETECTION_KEYS = {
    "person": "persons_detected",
    "gun": "guns_detected",
    "vehicle": "vehicles_detected",
    "plate": "plates_detected",
}

# Numeric summary fields copied into each prediction log line
SUMMARY_FIELDS = (
    "frames_processed",
    "fps_input",
    "processing_seconds",
    "processing_fps",
    *DETECTION_KEYS.values(),
    "armed_persons",
    "threat_frames",
    "evidence_saved",
)

# Columns compared by the drift report. Counts are divided by frames so short and long videos compare fairly
# (main.py's armed_persons counts person-frames with a gun overlap, so it grows with video length too).
DRIFT_FEATURES = (
    "persons_per_frame",
    "guns_per_frame",
    "vehicles_per_frame",
    "plates_per_frame",
    "armed_per_frame",
    "threat_frame_ratio",
    "processing_fps",
)


def _num(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def count_getaway_alerts(summary, evidence_files=None):
    """Getaway-vehicle evidence events: the summary key if present, else getaway_frame*.jpg evidence files."""
    if "getaway_vehicles" in summary:
        return int(_num(summary["getaway_vehicles"]))
    return sum(1 for f in evidence_files or () if Path(str(f)).name.startswith("getaway_frame"))


def features_from_record(record):
    """Drift features from a summary dict or a prediction log line."""
    frames = max(_num(record.get("frames_processed")), 1.0)
    return {
        "persons_per_frame": _num(record.get("persons_detected")) / frames,
        "guns_per_frame": _num(record.get("guns_detected")) / frames,
        "vehicles_per_frame": _num(record.get("vehicles_detected")) / frames,
        "plates_per_frame": _num(record.get("plates_detected")) / frames,
        "armed_per_frame": _num(record.get("armed_persons")) / frames,
        "threat_frame_ratio": _num(record.get("threat_frames")) / frames,
        "processing_fps": _num(record.get("processing_fps")),
    }
