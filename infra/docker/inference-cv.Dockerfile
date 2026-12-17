ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 appuser \
    && mkdir -p /models \
    && chown -R appuser:appuser /models

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
COPY services/inference-cv/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --extra-index-url ${TORCH_INDEX_URL} -r requirements.txt

# OpenCV runtime shared library placed after pip layer to preserve wheel cache
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY services/inference-cv/ ./
RUN chown -R appuser:appuser /app

USER appuser

EXPOSE 8001
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
