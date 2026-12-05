"""Decide whether the model should be retrained, from reports/drift.json and params.yaml (monitoring section).

    python -m monitoring.retrain_trigger [--drift reports/drift.json] [--params params.yaml]

Exit codes: 0 = no retraining needed, 1 = retraining needed (reports/retrain_needed.json written),
2 = drift.json missing or unreadable (run python -m monitoring.drift first).

Retraining is needed when, with at least min_rows current rows:
  - drift was detected and drift_share >= drift_share_threshold, or
  - error_rate (failed pipeline runs in the log window) > max_error_rate.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from monitoring.drift import DEFAULT_PARAMS, load_monitoring_params

DEFAULT_DRIFT = Path("reports") / "drift.json"


def evaluate(drift, params):
    """List of human-readable reasons to retrain (empty = no retraining)."""
    n_current = int(drift.get("n_current") or 0)
    n_errors = int(drift.get("n_errors") or 0)
    if n_current + n_errors < int(params["min_rows"]):
        return []

    reasons = []
    share, threshold = float(drift.get("drift_share") or 0.0), float(params["drift_share_threshold"])
    if drift.get("drift_detected") and share >= threshold:
        features = ", ".join(drift.get("drifted_features") or []) or "n/a"
        reasons.append(f"data drift: share {share:.2f} >= {threshold:.2f} ({features})")
    error_rate, max_error_rate = float(drift.get("error_rate") or 0.0), float(params["max_error_rate"])
    if error_rate > max_error_rate:
        reasons.append(f"error rate {error_rate:.2f} > {max_error_rate:.2f}")
    return reasons


def run_trigger(drift_path=DEFAULT_DRIFT, params_path=DEFAULT_PARAMS, out_path=None):
    """Returns the exit code; writes retrain_needed.json next to drift.json when retraining is needed."""
    drift_path = Path(drift_path)
    out_path = Path(out_path) if out_path else drift_path.parent / "retrain_needed.json"
    try:
        drift = json.loads(drift_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        print(f"ERROR: cannot read {drift_path} ({e}). Run: python -m monitoring.drift", file=sys.stderr)
        return 2

    params = load_monitoring_params(params_path)
    reasons = evaluate(drift, params)
    if not reasons:
        if out_path.exists():
            out_path.unlink()  # a stale file from an earlier run would be misleading
        print("No retraining needed." + (f" ({drift['reason']})" if drift.get("reason") else ""))
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "retrain_needed": True,
        "reasons": reasons,
        "drift_share": drift.get("drift_share"),
        "drifted_features": drift.get("drifted_features", []),
        "error_rate": drift.get("error_rate"),
        "n_current": drift.get("n_current"),
        "thresholds": {k: params[k] for k in ("min_rows", "drift_share_threshold", "max_error_rate")},
        "drift_report": str(drift_path),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2), encoding="utf-8")
    print("Retraining needed: " + "; ".join(reasons))
    print(f"Written: {out_path}")
    return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="Exit 1 when drift/error thresholds say the model needs retraining")
    parser.add_argument("--drift", default=str(DEFAULT_DRIFT), help="drift.json from python -m monitoring.drift")
    parser.add_argument("--params", default=str(DEFAULT_PARAMS), help="params.yaml with a monitoring section")
    parser.add_argument("--out", default=None, help="Default: retrain_needed.json next to drift.json")
    args = parser.parse_args(argv)
    sys.exit(run_trigger(args.drift, args.params, args.out))


if __name__ == "__main__":
    main()
