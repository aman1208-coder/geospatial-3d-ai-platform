"""Queue abstraction over arq + Redis for 3DGS background jobs, cancellation, and telemetry."""

import json
import logging
import uuid
from typing import Any, Protocol

from arq.connections import ArqRedis, RedisSettings, create_pool
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.config import settings
from app.core.circuit_breaker import CircuitBreaker

logger = logging.getLogger(__name__)

QUEUE_TRIP_EXCEPTIONS: tuple[type[BaseException], ...] = (OSError, TimeoutError, RedisError)
ARQ_QUEUE_KEY = "arq:queue"
WORKER_HEARTBEAT_PREFIX = "geo:3dgs:workers:heartbeat:"


class JobQueuePublisherProtocol(Protocol):
    async def enqueue_job(self, job_id: uuid.UUID, *, retry_seq: int = 0) -> None: ...
    async def publish_cancel(self, job_id: uuid.UUID) -> None: ...
    async def get_queue_depth(self) -> int: ...
    async def get_worker_heartbeats(self) -> list[dict[str, Any]]: ...


class ArqJobQueuePublisher:
    def __init__(self, redis_override: Redis | None = None) -> None:
        self._pool: ArqRedis | None = None
        self._redis_override = redis_override
        self.breaker = CircuitBreaker(
            service_name="job_queue",
            failure_threshold=settings.circuit_breaker_failure_threshold,
            recovery_seconds=settings.circuit_breaker_recovery_seconds,
        )

    async def _get_pool(self) -> ArqRedis:
        if self._pool is None:
            self._pool = await create_pool(RedisSettings.from_dsn(settings.arq_redis_url))
        return self._pool

    async def _raw_redis(self) -> Redis:
        if self._redis_override is not None:
            return self._redis_override
        return await self._get_pool()

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.aclose()
            self._pool = None

    async def enqueue_job(self, job_id: uuid.UUID, *, retry_seq: int = 0) -> None:
        dedup_id = f"3dgs:{job_id}" if retry_seq == 0 else f"3dgs:{job_id}:retry:{retry_seq}"

        async def _push() -> None:
            if self._redis_override is not None:
                # Test-mode Redis sorted-set push matching arq queue depth inspection
                await self._redis_override.zadd(ARQ_QUEUE_KEY, {dedup_id: float(retry_seq)})
                return
            pool = await self._get_pool()
            await pool.enqueue_job(
                "process_reconstruction_job",
                str(job_id),
                _job_id=dedup_id,
            )

        await self.breaker.call(_push, trip_exceptions=QUEUE_TRIP_EXCEPTIONS)

    async def publish_cancel(self, job_id: uuid.UUID) -> None:
        try:
            r = await self._raw_redis()
            payload = json.dumps({"action": "cancel", "job_id": str(job_id)})
            await r.publish(f"geo:jobs:control:{job_id}", payload)
        except QUEUE_TRIP_EXCEPTIONS as exc:
            logger.warning("Failed to publish Redis cancel signal for job '%s': %s", job_id, exc)

    async def get_queue_depth(self) -> int:
        try:
            r = await self._raw_redis()
            return int(await r.zcard(ARQ_QUEUE_KEY))
        except QUEUE_TRIP_EXCEPTIONS:
            return 0

    async def get_worker_heartbeats(self) -> list[dict[str, Any]]:
        try:
            r = await self._raw_redis()
            heartbeats: list[dict[str, Any]] = []
            async for key in r.scan_iter(f"{WORKER_HEARTBEAT_PREFIX}*"):
                raw = await r.get(key)
                if raw:
                    heartbeats.append(json.loads(raw))
            return heartbeats
        except QUEUE_TRIP_EXCEPTIONS:
            return []


job_queue_publisher = ArqJobQueuePublisher()
