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
ARG OCR_REC_MODEL=PP-OCRv6_medium_rec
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
ARG PLATE_MODEL_URL=https://huggingface.co/morsetechlab/yolov11-license-plate-detection/resolve/251a30d7daedca065f56e04b0af04052c907c68f/license-plate-finetune-v1n.onnx
ARG PLATE_MODEL_SHA256=693133a1db97a3ba1e90068986f80afb72c3fcddb681e57181a89a9a3dc351d6
RUN curl -fsSL -o /app/models/plate-yolov11n.onnx "$PLATE_MODEL_URL" && \
    echo "$PLATE_MODEL_SHA256  /app/models/plate-yolov11n.onnx" | sha256sum -c -

EXPOSE 8086

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8086/health || exit 1

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8086"]
