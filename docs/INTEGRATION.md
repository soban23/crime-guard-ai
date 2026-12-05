# Monitoring integration (app.py, Dockerfile, docker-compose)

**Status: done.** The changes below are in `app.py`, `Dockerfile`, `docker-compose.yml`, `.dockerignore` and
`.env.example`. This page records what was added and why. Nothing in `app.py` changes behaviour: the additions
only count, time and log what the app already does.

| Piece | What it gives |
|---|---|
| `monitoring/metrics.py` | `GET /metrics` for Prometheus: request count / latency / errors per endpoint and status, videos and frames processed, processing FPS, detections per class, armed-person and getaway-vehicle alerts, pipeline failures |
| `monitoring/logger.py` | one JSON line per processed video in `logs/predictions.jsonl` (path: env `PREDICTION_LOG`). Numbers and the run id only, never frames, images or file names |
| `monitoring/drift.py` | `python -m monitoring.drift` → `reports/drift_report.html` + `reports/drift.json` (Evidently) |
| `monitoring/retrain_trigger.py` | `python -m monitoring.retrain_trigger` → exit 1 + `reports/retrain_needed.json` when retraining is needed |
| `monitoring/prometheus.yml`, `monitoring/grafana/` | Prometheus scrape config, Grafana datasource + "Crime Guard AI" dashboard |

## 1. app.py

### Imports

Put `import time` with the standard-library imports and the two `monitoring` lines in their own block after
the `werkzeug` imports. That is the order ruff's isort check expects.

```python
import time

from monitoring.logger import log_failure, log_prediction
from monitoring.metrics import (
    record_pipeline_failure,
    record_summary,
    register_metrics_route,
    track_request,
)
```

### `/metrics` route (right after `app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE`)

```python
register_metrics_route(app)
```

### Decorators on `/predict` and `/run`

`@track_request(...)` goes **under** `@app.route(...)`:

```python
@app.route("/predict", methods=["POST"])
@track_request("predict")
def predict():
    ...


@app.route("/run", methods=["POST"])
@track_request("run")
def run():
    ...
```

`/run` always answers with a redirect (302), even when the analysis fails. Its failures therefore show up in
`crimeguard_pipeline_failures_total` (added in the next step), not as 5xx in the request metrics.

### Record and log every pipeline run

`/predict` and `/run` both go through `execute_pipeline()`, so this is the one place to hook in. Rename the
existing function to `_execute_pipeline` (body unchanged) and add this wrapper below it:

```python
def execute_pipeline(input_path):
    """Run the pipeline, then update metrics and the prediction log. Monitoring never breaks a request."""
    start = time.perf_counter()
    payload, status_code = _execute_pipeline(input_path)
    latency = time.perf_counter() - start

    try:
        if status_code == 200:
            evidence = [Path(url).name for url in payload["evidence"]]
            record_summary(payload["summary"], latency, evidence)
            log_prediction(payload["summary"], payload["run_id"], latency, evidence)
        else:
            record_pipeline_failure(status_code)
            log_failure(status_code, latency)
    except Exception:
        app.logger.exception("Monitoring update failed.")

    return payload, status_code
```

Notes:
- The evidence file names are only used to count `getaway_frame*.jpg` files, because main.py's summary has
  no getaway counter. They are not written to the log.
- Metrics are kept in memory per process. That is right for the current `gunicorn -w 1`. With more
  workers, prometheus_client's multiprocess mode would be needed.
- `/metrics` is unauthenticated, like `/health`. It holds counts only, no video data.

## 2. Dockerfile

Install the monitoring deps in their own layer, before `COPY . .`, so code edits don't reinstall them:

```dockerfile
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY monitoring/requirements.txt monitoring/requirements.txt
RUN pip install --no-cache-dir -r monitoring/requirements.txt
```

And create the log folder with the other runtime folders:

```dockerfile
RUN mkdir -p uploads outputs evidence logs /tmp/Ultralytics \
```

`.dockerignore` should also exclude runtime output: add `logs/` and `reports/`. Do **not** exclude
`monitoring/`, because the app imports it.

## 3. docker-compose.yml

Prometheus scrapes `app:5000` (see `monitoring/prometheus.yml`). The app service has the network alias `app`
and a log folder mount, and there are two more services (excerpt; see `docker-compose.yml`):

```yaml
services:
  crime-guard-ai:
    # ... existing build / ports / environment / volumes ...
    environment:
      FLASK_SECRET_KEY: ${FLASK_SECRET_KEY:-change-this-before-deployment}
      PREDICTION_LOG: /app/logs/predictions.jsonl
    volumes:
      # ... existing volumes ...
      - ./logs:/app/logs
    networks:
      default:
        aliases: [app]

  prometheus:
    image: prom/prometheus:v3.5.0
    container_name: crime-guard-prometheus
    volumes:
      - ./monitoring/prometheus.yml:/etc/prometheus/prometheus.yml:ro
      - prometheus-data:/prometheus
    ports:
      - "9090:9090"
    depends_on:
      - crime-guard-ai
    restart: unless-stopped

  grafana:
    image: grafana/grafana:12.1.0
    container_name: crime-guard-grafana
    environment:
      GF_SECURITY_ADMIN_USER: admin
      GF_SECURITY_ADMIN_PASSWORD: ${GRAFANA_ADMIN_PASSWORD:?set GRAFANA_ADMIN_PASSWORD in .env}
      GF_USERS_ALLOW_SIGN_UP: "false"
    volumes:
      - ./monitoring/grafana/provisioning:/etc/grafana/provisioning:ro
      - ./monitoring/grafana/dashboards:/var/lib/grafana/dashboards:ro
      - grafana-data:/var/lib/grafana
    ports:
      - "3000:3000"
    depends_on:
      - prometheus
    restart: unless-stopped

volumes:
  prometheus-data:
  grafana-data:
```

- The Grafana password has to come from `.env`, which is git-ignored: `cp .env.example .env` and set
  `GRAFANA_ADMIN_PASSWORD`. Without it, `docker compose up` stops with an error; there is no default password.
- The bind-mounted `./logs` has the same Linux ownership caveat as `uploads/`, `outputs/` and `evidence/`:
  the folder must be writable by the container's `appuser`.

Then open http://localhost:9090/targets (the target should be UP) and http://localhost:3000. The dashboard is
under **Dashboards → Crime Guard AI**.

## 4. Drift check and retrain trigger

Run on the host against the mounted log, or inside the container:

```bash
python -m monitoring.drift --current logs/predictions.jsonl
python -m monitoring.retrain_trigger      # exit 0 = fine, 1 = retrain (reports/retrain_needed.json), 2 = no drift.json
```

Thresholds are in `params.yaml` → `monitoring` (`min_rows`, `drift_share_threshold`, `max_error_rate`).

`monitoring/reference/reference.csv` and `monitoring/sample_predictions.jsonl` are **synthetic** until real
runs exist. Once the app has processed enough real videos, rebuild the reference from them:

```bash
python -m monitoring.build_reference --source logs/predictions.jsonl
```

Demo with the committed sample, which is drifted on purpose:

```bash
python -m monitoring.drift --current monitoring/sample_predictions.jsonl
```
