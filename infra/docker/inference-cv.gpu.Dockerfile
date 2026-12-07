# ==============================================================================
# Isolated GPU Inference Container for Computer Vision (Phase 3)
# Models: YOLO11n (Detection), SegFormer-B0 (Segmentation), Depth Anything V2 Small
# Runtime: CUDA 12.4.1 + cuDNN 9 + PyTorch 2.5.1+cu124 + ONNX Runtime GPU 1.20.1
# Note: Pretrained weights are NOT downloaded during build; mount approved
#       checkpoints read-only at /models (`MODEL_CACHE_DIR=/models`).
# Build from monorepo root:
#   docker build -f infra/docker/inference-cv.gpu.Dockerfile -t geo-inference-cv:gpu .
# ==============================================================================

FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3-pip \
    curl \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.11 /usr/bin/python \
    && python -m pip install --no-cache-dir --upgrade pip setuptools wheel

WORKDIR /app

COPY services/inference-cv/requirements.txt ./requirements.txt
RUN grep -vE '^(torch|torchvision|onnxruntime)==' ./requirements.txt > ./requirements.base.txt \
    && pip install --no-cache-dir \
       --index-url https://download.pytorch.org/whl/cu124 \
       torch==2.5.1+cu124 \
       torchvision==0.20.1+cu124 \
    && pip install --no-cache-dir onnxruntime-gpu==1.20.1 -r ./requirements.base.txt \
    && rm -f ./requirements.base.txt

RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /models \
    && chown -R appuser:appuser /app /models

COPY services/inference-cv/ ./
RUN chown -R appuser:appuser /app

USER appuser

ENV COMPUTE_DEVICE=cuda \
    ONNX_EXECUTION_PROVIDER=CUDAExecutionProvider \
    MODEL_CACHE_DIR=/models \
    ALLOW_SYNTHETIC_WEIGHTS_FALLBACK=false

EXPOSE 8001
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
