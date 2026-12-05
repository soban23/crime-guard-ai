"""Data-drift check: recent prediction log rows vs. the reference set, with Evidently.

    python -m monitoring.drift [--current logs/predictions.jsonl] [--reference monitoring/reference/reference.csv]

Writes <out_dir>/drift_report.html and <out_dir>/drift.json:
    {drift_detected, drift_share, drifted_features, n_current, n_reference, ...}
With fewer than min_rows usable rows on either side, no test is run: drift_detected is false and "reason"
says why. Failed runs in the log are not compared, but are counted into error_rate.
"""

import argparse
import html
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from monitoring.features import DRIFT_FEATURES, features_from_record
from monitoring.logger import prediction_log_path, read_predictions

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = ROOT / "monitoring" / "reference" / "reference.csv"
DEFAULT_PARAMS = ROOT / "params.yaml"
DEFAULT_OUT_DIR = "reports"
DEFAULT_WINDOW = 200
MONITORING_DEFAULTS = {"min_rows": 10, "drift_share_threshold": 0.5, "max_error_rate": 0.2}


def load_monitoring_params(path=DEFAULT_PARAMS):
    """The monitoring section of params.yaml, with defaults for anything missing."""
    params = dict(MONITORING_DEFAULTS)
    path = Path(path)
    if path.is_file():
        with open(path, encoding="utf-8") as f:
            params.update((yaml.safe_load(f) or {}).get("monitoring") or {})
    return params


def load_reference(path):
    """Reference features from a CSV (lines starting with # are comments)."""
    df = pd.read_csv(path, comment="#")
    missing = [c for c in DRIFT_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Reference file {path} is missing columns: {', '.join(missing)}")
    return df[list(DRIFT_FEATURES)].astype(float)


def load_current(path, window=DEFAULT_WINDOW):
    """(features of the successful runs among the last `window` log rows, number of failed runs among them)."""
    rows = read_predictions(path)[-window:] if window else read_predictions(path)
    ok = [r for r in rows if r.get("status", "ok") == "ok"]
    n_errors = len(rows) - len(ok)
    df = pd.DataFrame([features_from_record(r) for r in ok], columns=list(DRIFT_FEATURES)).astype(float)
    return df, n_errors


def _feature_drifted(method, score, threshold):
    # p-value tests (K-S, chi-square, ...) flag drift below the threshold; distance metrics at or above it
    return score < threshold if "p_value" in method else score >= threshold


def _evidently_drift(current, reference, drift_share_threshold, html_path):
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(numerical_columns=list(DRIFT_FEATURES))
    cur = Dataset.from_pandas(current, data_definition=definition)
    ref = Dataset.from_pandas(reference, data_definition=definition)
    report = Report([DataDriftPreset(columns=list(DRIFT_FEATURES), drift_share=drift_share_threshold)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        snapshot = report.run(current_data=cur, reference_data=ref)

    scores = {}
    for metric in snapshot.dict()["metrics"]:
        config = metric.get("config", {})
        if config.get("type", "").endswith("ValueDrift") and config.get("column") in DRIFT_FEATURES:
            score = float(metric["value"])
            method, threshold = config.get("method", ""), float(config.get("threshold", 0.05))
            scores[config["column"]] = {
                "method": method,
                "score": score,
                "threshold": threshold,
                "drifted": _feature_drifted(method, score, threshold),
            }

    # The HTML embeds Evidently's bundled JS/fonts, read from the installed package. If that read fails
    # (e.g. a file briefly locked by a sync client), keep the drift result and write a fallback page.
    html_error = None
    try:
        snapshot.save_html(str(html_path))
    except OSError as e:
        html_error = f"{type(e).__name__}: {e}"
        _write_placeholder_html(html_path, f"HTML report could not be rendered ({html_error}). See drift.json.")
    return scores, html_error


def _write_placeholder_html(path, message):
    path.write_text(
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Drift report</title></head>"
        f"<body><h1>Drift report</h1><p>{html.escape(message)}</p></body></html>",
        encoding="utf-8",
    )


def run_drift(current_path=None, reference_path=DEFAULT_REFERENCE, out_dir=DEFAULT_OUT_DIR,
              window=DEFAULT_WINDOW, min_rows=None, drift_share_threshold=None, params_path=DEFAULT_PARAMS):
    """Compare, write the HTML report and drift.json, and return the drift.json dict."""
    params = load_monitoring_params(params_path)
    min_rows = int(params["min_rows"] if min_rows is None else min_rows)
    threshold = float(params["drift_share_threshold"] if drift_share_threshold is None else drift_share_threshold)

    current_path = prediction_log_path(current_path)
    current, n_errors = load_current(current_path, window)
    reference = load_reference(reference_path)
    n_total = len(current) + n_errors

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path, json_path = out_dir / "drift_report.html", out_dir / "drift.json"

    result = {
        "drift_detected": False,
        "drift_share": 0.0,
        "drifted_features": [],
        "n_current": len(current),
        "n_reference": len(reference),
        "n_errors": n_errors,
        "error_rate": round(n_errors / n_total, 4) if n_total else 0.0,
        "drift_share_threshold": threshold,
        "min_rows": min_rows,
        "window": window,
        "current_path": str(current_path),
        "reference_path": str(reference_path),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    if len(current) < min_rows or len(reference) < min_rows:
        result["reason"] = (
            f"not enough rows: {len(current)} current and {len(reference)} reference, need at least {min_rows} each"
        )
        _write_placeholder_html(html_path, result["reason"])
    else:
        scores, html_error = _evidently_drift(current, reference, threshold, html_path)
        drifted = [name for name in DRIFT_FEATURES if scores.get(name, {}).get("drifted")]
        share = len(drifted) / len(DRIFT_FEATURES)
        result.update({
            "drift_detected": bool(drifted) and share >= threshold,
            "drift_share": round(share, 4),
            "drifted_features": drifted,
            "feature_scores": scores,
        })
        if html_error:
            result["html_report_error"] = html_error

    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Evidently drift check: prediction log vs reference set")
    parser.add_argument("--current", default=None, help="Prediction log (default: $PREDICTION_LOG or logs/predictions.jsonl)")
    parser.add_argument("--reference", default=str(DEFAULT_REFERENCE), help="Reference CSV")
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR, help="Where drift_report.html and drift.json go")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW, help="Use only the last N log rows (0 = all)")
    parser.add_argument("--min_rows", type=int, default=None, help="Default: monitoring.min_rows in params.yaml")
    parser.add_argument("--params", default=str(DEFAULT_PARAMS), help="params.yaml with a monitoring section")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    result = run_drift(args.current, args.reference, args.out_dir, args.window, args.min_rows,
                       params_path=args.params)
    print(f"Rows          : {result['n_current']} current / {result['n_reference']} reference")
    if "reason" in result:
        print(f"Skipped       : {result['reason']}")
    else:
        print(f"Drift share   : {result['drift_share']:.2f} (threshold {result['drift_share_threshold']})")
        print(f"Drifted       : {', '.join(result['drifted_features']) or 'none'}")
    print(f"Drift         : {'DETECTED' if result['drift_detected'] else 'no'}")
    print(f"Report        : {Path(args.out_dir) / 'drift_report.html'}")
    return result


if __name__ == "__main__":
    main()
