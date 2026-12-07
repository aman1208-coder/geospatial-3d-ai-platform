"""arq async worker scaffold for lightweight queue orchestration (no business logic)."""

from typing import Any

from arq.connections import RedisSettings

from worker.config import settings


async def health_ping(ctx: dict[str, Any]) -> dict[str, str]:
    return {"status": "ok", "worker": "workers-3dgs-arq"}


class WorkerSettings:
    functions = [health_ping]
    redis_settings = RedisSettings.from_dsn(settings.arq_redis_url)
