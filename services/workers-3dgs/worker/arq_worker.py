"""arq async worker entrypoint for Phase 2 3D Gaussian Splatting jobs."""

import uuid
from typing import Any

from arq import cron
from arq.connections import RedisSettings
from redis.asyncio import Redis

from worker.config import settings
from worker.db import SqlAlchemyWorkerJobStore
from worker.engines.splatfacto_engine import NerfstudioSplatfactoEngine
from worker.pipeline import ReconstructionWorkerPipeline
from worker.storage import S3WorkerStorageAdapter
from worker.telemetry import publish_worker_heartbeat


async def startup(ctx: dict[str, Any]) -> None:
    job_store = SqlAlchemyWorkerJobStore(settings.database_url)
    storage = S3WorkerStorageAdapter()
    engine = NerfstudioSplatfactoEngine()
    pubsub_redis = Redis.from_url(settings.redis_url, decode_responses=True)

    ctx["job_store"] = job_store
    ctx["pubsub_redis"] = pubsub_redis
    ctx["pipeline"] = ReconstructionWorkerPipeline(
        job_store=job_store,
        storage=storage,
        engine=engine,
        pubsub_redis=pubsub_redis,
    )
    await publish_worker_heartbeat(pubsub_redis)


async def shutdown(ctx: dict[str, Any]) -> None:
    store: SqlAlchemyWorkerJobStore | None = ctx.get("job_store")
    pubsub_redis: Redis | None = ctx.get("pubsub_redis")
    if store is not None:
        await store.close()
    if pubsub_redis is not None:
        await pubsub_redis.aclose()


async def process_reconstruction_job(ctx: dict[str, Any], job_id: str) -> dict[str, Any]:
    pipeline: ReconstructionWorkerPipeline = ctx["pipeline"]
    return await pipeline.execute_job(uuid.UUID(job_id))


async def heartbeat_tick(ctx: dict[str, Any]) -> None:
    pubsub_redis: Redis = ctx["pubsub_redis"]
    await publish_worker_heartbeat(pubsub_redis)


def ping() -> dict[str, str]:
    return {"status": "ok", "worker": "workers-3dgs", "queue": "arq"}


async def health_ping(_ctx: dict[str, Any]) -> dict[str, str]:
    return {"status": "ok", "worker": "workers-3dgs-arq"}


class WorkerSettings:
    functions = [process_reconstruction_job, health_ping]
    cron_jobs = [cron(heartbeat_tick, second={0, 15, 30, 45})]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(settings.arq_redis_url)
    # Strictly 1 concurrent 3DGS job per worker process to prevent GPU VRAM thrashing
    max_jobs = 1
    # High ceiling; individual job wall-clock timeouts are enforced inside pipeline.execute_job
    job_timeout = 7200
    max_tries = 5
