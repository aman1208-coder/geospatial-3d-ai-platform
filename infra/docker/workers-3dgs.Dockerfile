ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY services/workers-3dgs/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY services/workers-3dgs/ ./

CMD ["celery", "-A", "worker.celery_app:celery_app", "worker", "--loglevel=info"]
