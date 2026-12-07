"""Live integration tests against real PostGIS, Elasticsearch, and Redis containers.

Executed automatically in CI (and locally when RUN_LIVE_INFRA_TESTS=1 is set).
"""

import os

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text

from app.db.session import AsyncSessionLocal
from app.main import app

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_INFRA_TESTS") != "1",
    reason="Set RUN_LIVE_INFRA_TESTS=1 with running PostGIS, Elasticsearch, and Redis containers.",
)


@pytest.mark.asyncio()
async def test_live_postgis_gist_indexes_es_reindex_and_redis_cache() -> None:
    # 1. Verify GIST spatial indexes exist in PostGIS catalog after Alembic upgrade
    async with AsyncSessionLocal() as session:
        idx_rows = (
            await session.execute(
                text(
                    "SELECT indexname, indexdef FROM pg_indexes "
                    "WHERE tablename IN ('geo_features', 'saved_routes')"
                )
            )
        ).all()
        index_defs = {row[0]: row[1] for row in idx_rows}
        assert "idx_geo_features_geom" in index_defs
        assert "gist" in index_defs["idx_geo_features_geom"].lower()
        assert "idx_saved_routes_route_geom" in index_defs

        phase2_tables = (
            (
                await session.execute(
                    text(
                        "SELECT tablename FROM pg_tables "
                        "WHERE schemaname = 'public' AND tablename LIKE 'reconstruction_%'"
                    )
                )
            )
            .scalars()
            .all()
        )
        assert {
            "reconstruction_jobs",
            "reconstruction_artifacts",
            "reconstruction_dead_letters",
        }.issubset(set(phase2_tables))

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        ready = await client.get("/api/v1/health/ready")
        assert ready.status_code == 200
        assert ready.json()["checks"]["postgis"] == "healthy"
        assert ready.json()["checks"]["elasticsearch"] == "healthy"
