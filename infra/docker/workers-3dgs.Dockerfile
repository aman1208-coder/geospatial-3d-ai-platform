ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN useradd --create-home --uid 1000 appuser

COPY services/workers-3dgs/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY services/workers-3dgs/ ./
RUN chown -R appuser:appuser /app

USER appuser

CMD ["arq", "worker.arq_worker.WorkerSettings"]
