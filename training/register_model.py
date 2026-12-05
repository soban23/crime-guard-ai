"""Register a trained gun-detection model in the MLflow Model Registry.

Starts a run named register-<model stem>, logs the model file's name, size and sha256 as params,
optionally logs validation metrics, uploads only the single .pt file as an artifact, registers it as a new
model version and points an alias (default: production) at that version.

Tracking server: --mlflow_uri or $MLFLOW_TRACKING_URI, e.g. https://dagshub.com/<user>/<repo>.mlflow
or sqlite:///mlflow.db. Credentials are read by MLflow from MLFLOW_TRACKING_USERNAME and
MLFLOW_TRACKING_PASSWORD; this script never reads or stores them.
"""

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

# Keep in sync with MLFLOW_EXPERIMENT in training/train_gun_detection.py
DEFAULT_EXPERIMENT = "crime-guard-gun-detection"
DEFAULT_MODEL_NAME = "crime-guard-gun-detector"
DEFAULT_ALIAS = "production"


class RegistrationError(Exception):
    """A problem the user can fix (missing file, missing tracking URI, bad metrics file)."""


def sha256_of(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_metrics(metrics_path):
    """Read a flat JSON object of metrics; non-numeric values are skipped."""
    path = Path(metrics_path)
    if not path.is_file():
        raise RegistrationError(f"Metrics file not found: {path}")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise RegistrationError(f"Metrics file must contain a JSON object: {path}")
    return {
        key: float(value)
        for key, value in data.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    }


def dagshub_model_url(tracking_uri, name, version):
    """MLflow UI link for a model version on DagsHub; None for any other server."""
    if "dagshub.com" not in tracking_uri:
        return None
    return f"{tracking_uri.rstrip('/')}/#/models/{name}/versions/{version}"


def register_model(model_path, tracking_uri, name=DEFAULT_MODEL_NAME, alias=DEFAULT_ALIAS,
                   experiment=DEFAULT_EXPERIMENT, metrics_path=None):
    """Log the model file to a new run, register it as a new version and set the alias on it.

    Returns a dict with run_id, version, sha256, size_bytes and url (DagsHub only, else None).
    """
    model_path = Path(model_path)
    if not model_path.is_file():
        raise RegistrationError(
            f"Model file not found: {model_path}\n  Get the team models first, run: python -m dvc pull models.dvc"
        )
    if not tracking_uri:
        raise RegistrationError(
            "No MLflow tracking URI. Pass --mlflow_uri or set $MLFLOW_TRACKING_URI "
            "(e.g. https://dagshub.com/<user>/<repo>.mlflow)."
        )

    metrics = load_metrics(metrics_path) if metrics_path else {}
    sha256 = sha256_of(model_path)
    size_bytes = model_path.stat().st_size

    import mlflow
    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)

    with mlflow.start_run(run_name=f"register-{model_path.stem}") as run:
        mlflow.set_tag("stage", "registration")
        mlflow.log_params({
            "model_file": model_path.name,
            "model_size_bytes": size_bytes,
            "model_sha256": sha256,
        })
        if metrics:
            mlflow.log_metrics(metrics)
        # One file only, stored under the run's "model/" artifact folder.
        mlflow.log_artifact(str(model_path), artifact_path="model")
        run_id = run.info.run_id
        source = f"{run.info.artifact_uri.rstrip('/')}/model"

    try:
        client.create_registered_model(name)
    except MlflowException as e:
        if e.error_code != "RESOURCE_ALREADY_EXISTS":
            raise

    version = client.create_model_version(
        name=name,
        source=source,
        run_id=run_id,
        tags={"sha256": sha256, "model_file": model_path.name},
    ).version
    client.set_registered_model_alias(name, alias, version)

    return {
        "run_id": run_id,
        "version": str(version),
        "sha256": sha256,
        "size_bytes": size_bytes,
        "url": dagshub_model_url(tracking_uri, name, version),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Register a gun-detection model in the MLflow Model Registry")
    parser.add_argument("--model_path", type=str, default="models/best.pt", help="Path to the .pt weights file")
    parser.add_argument("--metrics", type=str, default="",
                        help="Optional metrics JSON to log, e.g. training/artifacts/metrics.json")
    parser.add_argument("--name", type=str, default=DEFAULT_MODEL_NAME, help="Registered model name")
    parser.add_argument("--alias", type=str, default=DEFAULT_ALIAS, help="Alias to point at the new version")
    parser.add_argument(
        "--mlflow_uri", type=str, default=os.environ.get("MLFLOW_TRACKING_URI", ""),
        help="MLflow tracking URI (default: $MLFLOW_TRACKING_URI)",
    )
    parser.add_argument("--experiment", type=str, default=DEFAULT_EXPERIMENT, help="MLflow experiment name")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        result = register_model(
            args.model_path,
            args.mlflow_uri,
            name=args.name,
            alias=args.alias,
            experiment=args.experiment,
            metrics_path=args.metrics or None,
        )
    except RegistrationError as e:
        sys.exit(f"ERROR: {e}")

    print(f"Run id        : {result['run_id']}")
    print(f"Model         : {args.name} version {result['version']} (alias '{args.alias}')")
    print(f"sha256        : {result['sha256']}")
    if result["url"]:
        print(f"DagsHub link  : {result['url']}")
    return result


if __name__ == "__main__":
    main()
