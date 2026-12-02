FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1

# Install system runtime dependencies: FFmpeg, OpenCV prerequisites, curl
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy dependency requirements
COPY requirements.txt .

# PyTorch comes from the CPU wheel index first: the default PyPI wheel bundles
# ~3 GB of CUDA libraries that a server without a GPU never uses. For a GPU
# host build with --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install --upgrade pip && \
    pip install --index-url "$TORCH_INDEX_URL" torch torchvision && \
    pip install -r requirements.txt

# PaddleOCR plate recognizer (OCR_ENGINE=paddle): fetch the model at build
# time, so the container never downloads it at start-up.
ARG OCR_REC_MODEL=PP-OCRv6_small_rec
ENV PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
RUN python -c "from paddleocr import TextRecognition; TextRecognition(model_name='${OCR_REC_MODEL}')"

# Copy application source code
COPY app/ ./app/
COPY scripts/ ./scripts/
COPY .env.example ./.env

# Create directories for models and snapshots
RUN mkdir -p /models /app/models /app/snapshots

# Licence-plate detector (YOLOv11n fine-tuned on plates, ONNX, AGPL-3.0):
# https://huggingface.co/morsetechlab/yolov11-license-plate-detection
# Pinned to a revision and checked by sha256, so a changed file fails the build.
# A copy already in models/ is used as is (some networks cannot resolve
# huggingface.co); otherwise it is downloaded.
COPY models/ ./models/
ARG PLATE_MODEL_URL=https://huggingface.co/morsetechlab/yolov11-license-plate-detection/resolve/251a30d7daedca065f56e04b0af04052c907c68f/license-plate-finetune-v1n.onnx
ARG PLATE_MODEL_SHA256=693133a1db97a3ba1e90068986f80afb72c3fcddb681e57181a89a9a3dc351d6
RUN if [ ! -f /app/models/plate-yolov11n.onnx ]; then \
        curl -fsSL -o /app/models/plate-yolov11n.onnx "$PLATE_MODEL_URL"; \
    fi && \
    echo "$PLATE_MODEL_SHA256  /app/models/plate-yolov11n.onnx" | sha256sum -c -

# Vehicle detector: models/yolov8n.pt when present (put it there on PCs whose
# network cannot reach GitHub), else Ultralytics downloads it at start-up.
# Weights are not in git, so the image must build without it (VPS deploy).
RUN if [ -f /app/models/yolov8n.pt ]; then cp /app/models/yolov8n.pt /app/yolov8n.pt; fi

EXPOSE 8086

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8086/health || exit 1

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8086"]
