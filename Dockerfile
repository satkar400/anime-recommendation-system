FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOST=0.0.0.0 \
    ARTIFACTS_DIR=/app/artifacts \
    LOG_LEVEL=INFO

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY main.py ./
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir .

COPY static ./static

RUN mkdir -p /app/artifacts /app/logs

EXPOSE 10000

CMD ["sh", "-c", "exec uvicorn src.app:app --host ${HOST:-0.0.0.0} --port ${PORT:-10000}"]
