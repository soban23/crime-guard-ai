FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY monitoring/requirements.txt monitoring/requirements.txt

RUN pip install --no-cache-dir -r monitoring/requirements.txt

RUN pip install --no-cache-dir gunicorn
RUN pip install --no-cache-dir "dvc[http]>=3.50,<4"

COPY . .
RUN chmod +x /app/start.sh

RUN mkdir -p uploads outputs evidence logs /tmp/Ultralytics \
    && useradd --create-home appuser \
    && chown -R appuser:appuser /app /tmp/Ultralytics

USER appuser

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=5)" || exit 1

CMD ["./start.sh"]
