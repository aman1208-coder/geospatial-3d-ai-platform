"""Celery application scaffold for asynchronous 3DGS jobs (no business logic)."""

from celery import Celery

from worker.config import settings

celery_app = Celery(
    "workers_3dgs",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
)


@celery_app.task(name="workers_3dgs.ping")
def ping() -> dict[str, str]:
    return {"status": "ok", "worker": "workers-3dgs"}
