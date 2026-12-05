# Docker stack test checklist

Run from the repo root on a machine where Docker works. The stack has 3 containers: the app (:5000),
Prometheus (:9090) and Grafana (:3000).

Commands are bash. In Windows PowerShell, use `curl.exe` instead of `curl` and `Copy-Item` instead of `cp`.

## 1. Get the models

Either pull them with DVC (needs your DagsHub token, see README → "Get the models"):

```bash
pip install -r requirements-dev.txt
python -m dvc pull models.dvc
```

or copy the 4 files into `models/`: `best.pt`, `vehicle_detection.pt`, `license_plate.pt`, `yolov8n.pt`.

Without them the stack still starts, but `/health` returns 503 and `/predict` can't run.

## 2. Prepare folders and `.env`

```bash
mkdir -p uploads outputs evidence logs          # PowerShell: mkdir uploads, outputs, evidence, logs
cp .env.example .env                            # then edit .env: set GRAFANA_ADMIN_PASSWORD (and FLASK_SECRET_KEY)
```

- `.env` is git-ignored, so never commit it.
- Without `GRAFANA_ADMIN_PASSWORD`, compose stops with "Set GRAFANA_ADMIN_PASSWORD in .env".
- **Linux only**, if your user id is not 1000 (check with `id -u`): run `echo "UID=$(id -u)" >> .env` and
  `echo "GID=$(id -g)" >> .env`, so the container can write to the bind-mounted folders.

## 3. Start

```bash
docker compose up --build -d
docker compose ps
```

**Expected:** 3 containers, `crime-guard-ai`, `crime-guard-prometheus` and `crime-guard-grafana`, all `Up`.
The app shows `(healthy)` with models. Without models it shows `(unhealthy)`, which is expected.
The first build takes several minutes because it downloads CPU torch and the monitoring dependencies.

## 4. Check each part

### Health

```bash
curl -i http://localhost:5000/health
```

| Models in `models/` | Expected |
|---|---|
| all 4 | `HTTP/1.1 200`, `{"status": "ok", "model_files_available": true, "missing_models": [], ...}` |
| missing | `HTTP/1.1 503`, `{"status": "degraded", "missing_models": [...], ...}` |

### Predict (needs the models)

```bash
curl -F "video=@tests/data/sample.mp4" http://localhost:5000/predict
```

**Expected:** `200` and JSON with `run_id`, `summary` (`persons_detected`, `guns_detected`, `vehicles_detected`,
`plates_detected`, `armed_persons`, `frames_processed`, `processing_fps`, ...), `output_video` and `evidence`.
The 3-second clip takes a few seconds to about a minute on CPU.

Then check that one line was added to the prediction log:

```bash
tail -n 1 logs/predictions.jsonl                # PowerShell: Get-Content logs\predictions.jsonl -Tail 1
```

### Metrics

```bash
curl -s http://localhost:5000/metrics | grep crimeguard_ | grep -v _created | head -20
```

**Expected:** lines such as `crimeguard_http_requests_total{endpoint="predict",status="200"} 1.0`,
`crimeguard_videos_processed_total 1.0`, `crimeguard_frames_processed_total ...` and
`crimeguard_detections_total{class="person"} ...`.

### Prometheus

Open http://localhost:9090/targets. **Expected:** job `crime-guard-ai`, endpoint `http://app:5000/metrics`, state **UP**.

Or check from the command line:

```bash
curl -s http://localhost:9090/api/v1/targets | grep -o '"health":"[a-z]*"'      # expect "health":"up"
```

### Grafana

```bash
curl -s http://localhost:3000/api/health                                           # expect "database": "ok"
curl -s -u admin:<your GRAFANA_ADMIN_PASSWORD> "http://localhost:3000/api/search?query=Crime"   # expect "title":"Crime Guard AI"
```

Open http://localhost:3000 and log in as `admin` with your `.env` password. Then go to **Dashboards → Crime Guard AI →
Crime Guard AI**.
- After the `/predict` above and about 30 seconds (Prometheus scrapes every 15 s), **Videos processed**,
  **Frames processed**, **Processing FPS**, **Detections per class** and **Alerts** show data.
- The rate and latency panels need a minute or two of traffic. Run `/predict` a couple of times.

## 5. Stop

```bash
docker compose down            # add -v to also delete the Prometheus/Grafana data volumes
```

## Screenshots for the report

1. `docker compose ps` with the 3 containers up.
2. `/health` response (`curl -i http://localhost:5000/health`).
3. `/predict` JSON output.
4. Grafana **Crime Guard AI** dashboard with data after at least one `/predict`.
5. Prometheus **Targets** page showing `crime-guard-ai` **UP**.
