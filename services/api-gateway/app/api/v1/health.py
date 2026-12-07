"""Liveness and dependency readiness probes with circuit-breaker diagnostics."""

from fastapi import APIRouter, Depends, Response, status

from app import __version__
from app.api.v1.auth import get_cache_manager
from app.clients.es_client import es_search_manager
from app.clients.queue_client import job_queue_publisher
from app.clients.redis_client import CacheManager
from app.clients.routing.osrm_adapter import osrm_routing_adapter
from app.clients.s3_client import s3_storage_adapter
from app.config import settings
from app.db.session import check_db_health, db_circuit_breaker

router = APIRouter(tags=["system"])


@router.get("/health")
async def liveness() -> dict[str, str]:
    return {"status": "ok", "service": "api-gateway", "version": __version__}


@router.get("/health/ready")
async def readiness(
    response: Response,
    cache: CacheManager = Depends(get_cache_manager),
) -> dict[str, object]:
    checks: dict[str, str] = {}
    core_ok = True

    try:
        await check_db_health()
        checks["postgis"] = "healthy"
    except Exception:
        checks["postgis"] = "unavailable"
        core_ok = False

    try:
        await es_search_manager.ping_strict()
        checks["elasticsearch"] = "healthy"
    except Exception:
        checks["elasticsearch"] = "unavailable"
        core_ok = False

    try:
        await cache.ping_strict()
        checks["redis"] = "healthy"
    except Exception:
        checks["redis"] = "degraded_cache_bypassed"

    checks["routing"] = (
        "dev_mock_enabled" if settings.routing_provider == "mock" else "osrm_configured"
    )

    if not core_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return {
        "status": "ready" if core_ok else "degraded",
        "service": "api-gateway",
        "version": __version__,
        "checks": checks,
        "circuit_breakers": [
            db_circuit_breaker.snapshot(),
            es_search_manager.breaker.snapshot(),
            cache.breaker.snapshot(),
            osrm_routing_adapter.breaker.snapshot(),
            s3_storage_adapter.breaker.snapshot(),
            job_queue_publisher.breaker.snapshot(),
        ],
    }
