# Crime Guard AI: system architecture

```mermaid
flowchart TB
    subgraph USERS["Users"]
        U(["Operator / API client"])
    end

    subgraph APP["Application container (Docker, gunicorn 1 worker)"]
        direction LR
        WEB["Flask web UI + REST API<br/>/upload, /run, /predict<br/>/health, /metrics"]
        PIPE["main.py pipeline"]
        subgraph MODELS["Detection models"]
            direction TB
            M1["yolov8n.pt<br/>persons + ByteTrack"]
            M2["best.pt<br/>guns"]
            M3["vehicle_detection.pt<br/>vehicles"]
            M4["license_plate.pt<br/>plates on vehicle crops"]
        end
        IOU["IoU linking<br/>armed person<br/>getaway vehicle"]
        OUT[("Annotated MP4<br/>evidence crops<br/>summary JSON")]
        LOG[("logs/<br/>predictions.jsonl")]
        WEB --> PIPE --> MODELS --> IOU --> OUT
        WEB --> LOG
    end

    subgraph MON["Monitoring"]
        direction LR
        PROM["Prometheus<br/>scrapes /metrics"] --> GRAF["Grafana<br/>dashboard"]
        DRIFT["Evidently drift check<br/>retrain.yml, weekly"] --> TRIG["Retrain<br/>trigger"] --> ISSUE["GitHub issue<br/>Retraining needed"]
    end

    subgraph TRAIN["Training (Colab GPU)"]
        direction LR
        REPRO["dvc repro"] --> P1["prepare"] --> P2["train"] --> P3["evaluate"] --> P4["register"]
    end

    subgraph DAGSHUB["DagsHub"]
        direction LR
        DVC[("DVC remote storage<br/>models.dvc, dataset")]
        MLF["MLflow tracking server"] --> REG["Model Registry<br/>crime-guard-gun-detector<br/>@production"]
    end

    subgraph CICD["CI/CD (GitHub Actions)"]
        direction LR
        LINT["ruff lint"] --> TEST["pytest<br/>dvc pull models"] --> BUILD["Docker build<br/>/health smoke test"] --> GHCR[("ghcr.io<br/>image")] --> CLOUD["Cloud<br/>(Hugging Face Spaces)"]
    end

    USERS -->|"1 video upload"| APP
    APP -->|"8 /metrics<br/>9 predictions log"| MON
    MON -->|"9 issue: retrain"| TRAIN
    TRAIN -->|"6 MLflow runs + registry<br/>dvc push models"| DAGSHUB
    DAGSHUB -->|"4 dvc pull models"| APP
    DAGSHUB -.->|"5 dataset"| TRAIN
    DAGSHUB -->|"7 models for tests"| CICD
    CICD -.->|"7 deploys image"| APP

    classDef store fill:#eef4ff,stroke:#4a6fa5,color:#1b2a41
    classDef alert fill:#fff1f0,stroke:#c0392b,color:#5b1a14
    class DVC,OUT,LOG,GHCR store
    class ISSUE,TRIG alert
```

Static exports: [architecture.png](architecture.png) and [architecture.svg](architecture.svg).

## How it connects

The numbers match the arrow labels in the diagram. Steps 2 and 3 happen inside the application container.

1. **User → app:** an operator uploads a video in the web UI (`/upload` → `/run`) or an API client posts it to `/predict`. Flask runs under gunicorn with 1 worker inside the Docker container.
2. **App → pipeline:** the app runs `main.py`. It detects persons with `yolov8n.pt` + ByteTrack, guns with `best.pt`, vehicles with `vehicle_detection.pt`, and plates with `license_plate.pt` on vehicle crops.
3. **Pipeline → results:** IoU linking flags armed persons (person ∩ gun) and getaway vehicles (armed person ∩ vehicle). It writes an annotated MP4, evidence crops and a summary JSON, which the app returns.
4. **DagsHub → app:** model weights are versioned with DVC (`models.dvc`) on DagsHub and fetched with `dvc pull`.
5. **Training:** on a Colab GPU, `dvc repro` runs prepare → train → evaluate → register on the DVC-tracked dataset.
6. **Training → DagsHub:** runs and metrics go to DagsHub MLflow, the model is registered as `crime-guard-gun-detector@production`, and the new weights go back with `dvc push`.
7. **CI/CD:** each push runs ruff → pytest (pulling models with DVC when secrets are set) → Docker build + `/health` smoke test. On `main`, the image is pushed to ghcr.io for deployment to the cloud (Hugging Face Spaces, planned).
8. **Metrics:** Prometheus scrapes `/metrics` and Grafana shows request rate, latency, errors, detections and alerts.
9. **Drift → retraining:** each processed video adds a line to `logs/predictions.jsonl`. The weekly `retrain.yml` runs the Evidently drift check and the retrain trigger. On drift it opens a GitHub issue, which sends the team back to training (step 5).
