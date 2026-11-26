# Image produksi layanan segmentasi atap SunSight (ONNX Runtime CPU-only).
# Target deploy: Railway. Port diambil dari `$PORT` yang disuntikkan platform;
# 8000 hanya nilai cadangan untuk menjalankan container secara lokal.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    MODEL_PATH=/app/src/roof_inference/weights/best_v3.onnx \
    MODEL_IMAGE_SIZE=1280 \
    MODEL_CONFIDENCE=0.18 \
    MODEL_IOU_THRESHOLD=0.40 \
    USE_CLAHE_LAB=true \
    MIN_CONTOUR_AREA_PX=140 \
    MODEL_VERSION=roof-v3.0.0 \
    PYTHONPATH=/app/src

WORKDIR /app

# libglib2.0-0 + libgl1 untuk cv2, curl untuk unduh bobot dan healthcheck.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

COPY pyproject.toml uv.lock ./
COPY src/ ./src/

RUN uv sync --frozen --no-dev

# Bobot tidak masuk Git (86 MB). Railway membangun dari repo, jadi berkas diunduh
# saat build dari asset release lalu diverifikasi sha256-nya: image harus gagal
# dibangun alih-alih menyala dengan bobot korup atau terpotong.
ARG WEIGHTS_URL="https://github.com/rafidtya/sunsight-ml/releases/download/roof-v3.0.0/best_v3.onnx"
ARG WEIGHTS_SHA256="c5fbc249ebabab1291104c35e7c00a4cabb12590f519f9c55ae5f1c1bed09b3b"
RUN set -eu; \
    mkdir -p /app/src/roof_inference/weights; \
    if [ -n "$WEIGHTS_URL" ]; then \
      curl -fL --retry 3 --retry-delay 5 "$WEIGHTS_URL" \
        -o /app/src/roof_inference/weights/best_v3.onnx; \
      test -s /app/src/roof_inference/weights/best_v3.onnx; \
      if [ -n "$WEIGHTS_SHA256" ]; then \
        echo "$WEIGHTS_SHA256  /app/src/roof_inference/weights/best_v3.onnx" | sha256sum -c -; \
      fi; \
    fi

ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD curl -fsS "http://localhost:${PORT}/ready" || exit 1

CMD ["sh", "-c", "exec uvicorn roof_inference.main:app --host 0.0.0.0 --port ${PORT} --workers 1"]
