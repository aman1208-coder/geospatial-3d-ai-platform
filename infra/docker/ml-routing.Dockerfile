ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
COPY services/ml-routing/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --extra-index-url ${TORCH_INDEX_URL} -r requirements.txt

COPY services/ml-routing/ ./

EXPOSE 8002
CMD ["uvicorn", "routing.main:app", "--host", "0.0.0.0", "--port", "8002"]
