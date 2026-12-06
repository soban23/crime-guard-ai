# Crime Guard AI — Video Threat Detection

Upload CCTV-style footage and get back an annotated video plus evidence images of:

- **Armed persons**: person tracking (YOLOv8n + ByteTrack) combined with a custom gun detector
  (Handgun / Machine_Gun). Once a tracked person is seen with a gun, they stay flagged.
- **Vehicles and license plates**: custom vehicle detector (bus, car, microbus, motorbike, pickup-van, truck);
  plates are detected inside each vehicle crop.
- **Getaway vehicles**: any vehicle overlapping an armed person is marked `GETAWAY`, and its crop and plate are saved.

```
Browser ──upload──▶ Flask (app.py) ──subprocess──▶ main.py ──▶ outputs/*.mp4 + evidence/*.jpg
                         ▲                                              │
                         └──────────── results page ◀───────────────────┘
```

## MLOps stack

| Concern | Tool | Where |
|---|---|---|
| Model / data versioning | **DVC** (remote: DagsHub storage) | `models.dvc`, `.dvc/config` |
| Reproducible training pipeline | **DVC pipeline** + params | `dvc.yaml`, `params.yaml` |
| Experiment tracking | **MLflow** (server: DagsHub) | `training/train_gun_detection.py --mlflow_uri ...` |
| Model registry | **MLflow Model Registry** (`crime-guard-gun-detector@production`) | `training/register_model.py` |
| Testing | **pytest** (unit + integration on a sample video) | `tests/` |
| Linting | **ruff** | `pyproject.toml` |
| Containerization | **Docker** + Compose (gunicorn, non-root, healthcheck) | `Dockerfile`, `docker-compose.yml` |
| CI/CD | **GitHub Actions**: lint → tests (+ `dvc pull`) → Docker build + smoke test → push to ghcr.io (main) | `.github/workflows/ci.yml` |
| Monitoring | **Prometheus** + **Grafana** (`/metrics`), prediction log, **Evidently** drift check + weekly retrain trigger | `monitoring/`, `.github/workflows/retrain.yml` |

## Project structure

```
├── main.py                 # detection pipeline (standalone or called by the web app)
├── app.py                  # Flask web app: upload → process → results, /health, /metrics
├── templates/              # index.html, processing.html, results.html
├── models.dvc              # DVC pointer to models/ (weights live in DVC remote, not git)
│   models/                 #   best.pt (gun, YOLOv8s) · vehicle_detection.pt · license_plate.pt · yolov8n.pt (persons)
├── training/               # gun-model training: script (MLflow-enabled), register_model.py, notebooks
├── monitoring/             # Prometheus metrics, prediction log, drift check, retrain trigger, Grafana
├── dvc.yaml, params.yaml   # training pipeline: prepare → train → evaluate
├── tests/                  # pytest; tests/data/sample.mp4 is a 3 s test clip
├── Dockerfile, docker-compose.yml, .dockerignore
├── .github/workflows/      # ci.yml (lint, tests, Docker, ghcr.io), retrain.yml (weekly drift check)
├── requirements.txt        # runtime  · requirements-dev.txt (pytest, ruff, dvc) · training/requirements.txt (mlflow)
└── pyproject.toml          # ruff + pytest config
```

## Setup (Windows / Linux / macOS)

Requires **Python 3.10–3.13** and git. No GPU needed (CPU runs at about 3–4 FPS on 640×480).

```bash
git clone <repo-url>
cd <repo-folder>
python -m venv venv
```

| OS | Activate |
|---|---|
| Windows PowerShell | `venv\Scripts\Activate.ps1` (if blocked: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`) |
| Windows cmd | `venv\Scripts\activate.bat` |
| Linux / macOS | `source venv/bin/activate` |

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # NVIDIA GPU: .../whl/cu124
pip install -r requirements.txt -r requirements-dev.txt -r monitoring/requirements.txt
```

### Get the models (DVC)

```bash
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <your-dagshub-username>
dvc remote modify origin --local password <your-dagshub-token>   # DagsHub → Settings → Tokens
dvc pull models.dvc
```

`--local` keeps your credentials in `.dvc/config.local`, which is never committed.
Always pull `models.dvc` specifically: a plain `dvc pull` also tries to fetch training-pipeline outputs that
only exist after someone runs training, and it errors on those.

## Run

### Web app

```bash
python app.py
```

Open http://127.0.0.1:5000, upload a video, then click **Start Processing** and wait. The page sits on a spinner
until processing is done; progress is printed in the terminal. The results page shows the annotated video,
armed-person evidence (first 2 frames per person) and getaway vehicles/plates.
**Exit & Clear** deletes all uploads, outputs and evidence. `GET /health` returns `{"status": "ok"}` when all 4 models are present.

### Docker

```bash
dvc pull models.dvc            # models are mounted into the container, not baked into the image
mkdir -p uploads outputs evidence logs   # PowerShell: mkdir uploads, outputs, evidence, logs
cp .env.example .env           # then set GRAFANA_ADMIN_PASSWORD (and FLASK_SECRET_KEY) in .env
docker compose up --build      # app :5000, Prometheus :9090, Grafana :3000
```

- **Create the folders before `docker compose up`.** If they don't exist, Docker creates them owned by root
  and the container user (uid 1000, or your `UID`/`GID`) can't write uploads, outputs, evidence or logs.
- **"unhealthy" without models is expected.** `/health` returns 503 until all 4 model files are in `models/`,
  and the container healthcheck reports that as unhealthy. Run `dvc pull models.dvc` to fix it.

### Pipeline only (no UI)

```bash
# Linux/macOS
INPUT_VIDEO=tests/data/sample.mp4 OUTPUT_VIDEO=out.mp4 EVIDENCE_DIR=evidence python main.py
# Windows PowerShell
$env:INPUT_VIDEO="tests\data\sample.mp4"; $env:OUTPUT_VIDEO="out.mp4"; python main.py
```

This writes `out.mp4`, `out_summary.json` (detection counts, processing FPS, codec) and evidence crops.

### Tests and lint

```bash
pytest                 # unit tests always run; integration tests run when models/ is present
ruff check .
```

## How detection works (`main.py`)

Per frame:

1. **Persons**: `yolov8n.pt` `.track(persist=True, classes=[0], conf=0.5)` gives stable track IDs.
2. **Guns**: `best.pt` with `conf=0.4`; boxes larger than 10% of the frame or smaller than 100 px² are dropped as false positives.
3. **Vehicles**: `vehicle_detection.pt` with `conf=0.4`.
4. **Plates**: `license_plate.pt` runs only on padded vehicle crops; coordinates are mapped back to the full frame.
5. **Correlation** (IoU):
   - person ∩ gun > 0.05 → **ARMED**. The track ID is remembered for the rest of the video, and a crop is saved as `person_id{N}_frame{M}.jpg`.
   - armed person ∩ vehicle > 0.1 → **GETAWAY**. The crop is saved as `getaway_frame{M}_v{K}.jpg`, and the plate inside it as `getaway_plate_frame{M}_v{K}.jpg`.
6. A HUD overlay is drawn and the frame is written to the output video.

The output is always H.264 MP4 so browsers can play it. If the local OpenCV build can't encode H.264 (common on
Windows/Linux pip builds), the video is re-encoded with the ffmpeg binary bundled in `imageio-ffmpeg`.

## Training (reference: needs a GPU + dataset)

`models/best.pt` was trained on Google Colab with `training/gun_detection_colab.ipynb` (YOLOv8s, 640px, batch 8,
70/30 video-level split, Gun_Action_Recognition_Dataset: Handgun / Machine_Gun / No_Gun videos with COCO-style
`label.json`). The notebook keeps its original outputs as a record of the run. **Don't train on a laptop.**

Reproduce on a GPU machine (dataset at `data/Gun_Action_Recognition_Dataset`):

```bash
pip install -r training/requirements.txt
export MLFLOW_TRACKING_URI=https://dagshub.com/<user>/<repo>.mlflow   # + MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD
dvc repro                      # prepare → train → evaluate, using params.yaml
dvc metrics show               # training/artifacts/metrics.json (mAP50, mAP50-95, precision, recall)
```

To promote a better model: copy `training/artifacts/models/gun_detection_best.pt` over `models/best.pt`, then
run `dvc add models`, `git commit models.dvc` and `dvc push`.

## MLflow Model Registry

`training/register_model.py` logs a weights file to a new MLflow run (name, size, sha256 and optional metrics)
and registers it as a new version of `crime-guard-gun-detector`, then moves the `production` alias to it.

```bash
pip install -r training/requirements.txt
export MLFLOW_TRACKING_URI=https://dagshub.com/<user>/<repo>.mlflow
export MLFLOW_TRACKING_USERNAME=<dagshub-username> MLFLOW_TRACKING_PASSWORD=<dagshub-token>
python training/register_model.py                 # registers models/best.pt
```

The `register` stage of `dvc.yaml` does the same after training (`dvc repro register`). Skip it with
`dvc repro evaluate` when no tracking server is configured.

## Monitoring

- **Metrics:** the app exposes `GET /metrics` (Prometheus format): request count, latency and errors per
  endpoint, videos and frames processed, processing FPS, detections per class, and armed-person / getaway alerts.
- **Dashboards:** with `docker compose up`, Prometheus (http://localhost:9090) scrapes the app and Grafana
  (http://localhost:3000, user `admin`, password from `.env`) shows the provisioned **Crime Guard AI** dashboard.
- **Prediction log:** every processed video adds one JSON line to `logs/predictions.jsonl` (counts and timings
  only, no frames or file names). The path is set with `PREDICTION_LOG`.
- **Drift check:** `python -m monitoring.drift --current logs/predictions.jsonl` compares recent runs with
  `monitoring/reference/reference.csv` (Evidently) and writes `reports/drift_report.html` + `reports/drift.json`.
  `python -m monitoring.retrain_trigger` exits 1 when `params.yaml` → `monitoring` thresholds say to retrain.
- **Weekly check:** `.github/workflows/retrain.yml` runs the drift check every Monday and opens or updates a
  "Retraining needed" issue. Retraining itself runs on a GPU (Colab or `dvc repro`), never on GitHub runners.
- The committed reference set and `monitoring/sample_predictions.jsonl` are synthetic until real runs replace
  them (`python -m monitoring.build_reference --source logs/predictions.jsonl`). Wiring details:
  `docs/INTEGRATION.md`.

## Team

| Member | Area | Files |
|---|---|---|
| Member 1 | Detection pipeline, models + DVC, tests, project setup | `main.py`, `models.dvc`, `.dvc/`, `.dvcignore`, `requirements*.txt`, `tests/conftest.py`, `tests/test_pipeline.py`, `tests/data/`, `README.md`, `.gitignore`, `.gitattributes` |
| Member 2 | Web app + Docker | `app.py`, `templates/`, `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `tests/test_app.py` |
| Member 3 | Training, MLflow, DVC pipeline, CI | `training/`, `dvc.yaml`, `params.yaml`, `.github/workflows/ci.yml`, `pyproject.toml`, `tests/test_training.py` |

## Cloud Deployment — AWS EC2

Crime Guard AI is being deployed as a Dockerized Flask application on an AWS EC2 Ubuntu instance.

### Architecture

- **Cloud provider:** Amazon Web Services (AWS)
- **Compute:** Amazon EC2
- **Operating system:** Ubuntu Server 24.04 LTS
- **Containerization:** Docker and Docker Compose
- **Application server:** Gunicorn
- **API:** Flask
- **Model storage:** DagsHub DVC remote

### Deployment Configuration

The application runs inside a Docker container. At startup, `start.sh` checks whether all four YOLO model files are available. If they are missing, it downloads them from the configured DagsHub DVC remote using credentials supplied through environment variables.

Configure these environment variables on the EC2 host:

- `DAGSHUB_USER` — DagsHub username
- `DAGSHUB_TOKEN` — DagsHub access token
- `FLASK_SECRET_KEY` — Secret key used by Flask

Do not commit credentials or secret values to GitHub.

### API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Application and model availability |
| `/predict` | POST | Upload a video for threat detection |
| `/metrics` | GET | Prometheus application metrics |

The API listens on port `5000` inside the container.

### Monitoring

Prometheus and Grafana are available through the project's Docker Compose monitoring stack. The application exposes metrics for HTTP requests, latency, video processing, and detection events.

### Deployment Status

The public API endpoint and deployment screenshots will be added after cloud deployment verification.
