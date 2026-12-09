# One image for every Python process: producer, scorer, report and training.
FROM python:3.12.16-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/tmp

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# The model artifact is baked in, so the image runs without retraining.
# docker-compose also mounts ./models read-only over it, so a retrained
# model is picked up by restarting the scorer, without a rebuild.
COPY src/ src/
COPY models/ models/
COPY data/stream_sessions.csv data/stream_sessions.csv

CMD ["python", "-m", "sessionrisk.scorer"]
