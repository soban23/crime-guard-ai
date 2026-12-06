#!/bin/sh
set -eu

echo "===== CRIME GUARD AI STARTUP ====="

mkdir -p models uploads outputs evidence logs

REQUIRED_MODELS="
models/best.pt
models/vehicle_detection.pt
models/license_plate.pt
models/yolov8n.pt
"

MODELS_MISSING=0

for model in $REQUIRED_MODELS; do
    if [ ! -s "$model" ]; then
        MODELS_MISSING=1
        break
    fi
done

if [ "$MODELS_MISSING" -eq 1 ]; then
    if [ -n "${DAGSHUB_USER:-}" ] && [ -n "${DAGSHUB_TOKEN:-}" ]; then
        echo "Models missing. Downloading from DagsHub..."
        if ! git -C /app rev-parse --is-inside-work-tree >/dev/null 2>&1; then
            echo "Initializing Git repository for DVC..."
            git -C /app init -q
        fi

        dvc remote modify origin --local auth basic
        dvc remote modify origin --local user "$DAGSHUB_USER"
        dvc remote modify origin --local password "$DAGSHUB_TOKEN"

        dvc pull models.dvc
        rm -f .dvc/config.local
        unset DAGSHUB_USER DAGSHUB_TOKEN

        echo "Model download completed."
    else
        echo "WARNING: Models are missing and DagsHub credentials are not configured."
        echo "The application will start, but /health will report unavailable models."
    fi
else
    echo "All four model files are already available."
fi

echo "Starting Gunicorn..."
exec gunicorn -w 1 -b "0.0.0.0:${PORT:-5000}" --timeout 3600 app:app
