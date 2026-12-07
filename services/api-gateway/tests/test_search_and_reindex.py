"""Tests for Elasticsearch query construction, non-fatal sync, and atomic alias re-indexing."""

from unittest.mock import AsyncMock

from elastic_transport import ConnectionError as ESConnectionError

from app.clients.es_client import ElasticsearchSearchManager
from app.core.security import hash_password
from app.schemas.common import BoundingBox, CoordinatePoint
from app.schemas.search import SearchQueryFilter
from tests.conftest import TestContext


def _mock_es_client() -> AsyncMock:
    es = AsyncMock()
    es.indices = AsyncMock()
    es.cluster = AsyncMock()
    return es


async def test_es_atomic_alias_reindex_swaps_and_removes_old_indices(
    ctx: TestContext,
) -> None:
    user = await ctx.user_repo.create(
        email="admin@example.com",
        hashed_password=hash_password("AdminPass123!"),
        full_name="Admin",
        role="admin",
    )
    rec = await ctx.feature_repo.create(
        owner_id=user.id,
        name="Solar Substation",
        description="Grid distribution node",
        category="energy",
        visibility="public",
        geometry={"type": "Point", "coordinates": [77.59, 12.97]},
        properties={"capacity_mw": 50},
    )
    assert rec.es_indexed_at is None

    es_mock = _mock_es_client()
    es_mock.bulk.return_value = {"errors": False}
    es_mock.indices.exists_alias.return_value = True
    es_mock.indices.get_alias.return_value = {"geo_platform_features_old": {}}

    manager = ElasticsearchSearchManager(client=es_mock)
    summary = await manager.reindex_from_repository(ctx.feature_repo)

    assert summary.status == "completed"
    assert summary.indexed_count == 1
    assert summary.removed_indices == ["geo_platform_features_old"]
    es_mock.indices.create.assert_awaited_once()
    es_mock.indices.update_aliases.assert_awaited_once()
    es_mock.indices.delete.assert_awaited_once_with(
        index="geo_platform_features_old", ignore_unavailable=True
    )
    # PostGIS source-of-truth row stamped with es_indexed_at
    updated_rec = await ctx.feature_repo.get_by_id(rec.id)
    assert updated_rec is not None and updated_rec.es_indexed_at is not None


async def test_es_outage_during_feature_write_preserves_postgis_commit(
    ctx: TestContext,
) -> None:
    await ctx.user_repo.create(
        email="editor2@example.com",
        hashed_password=hash_password("EditorPass123!"),
        full_name="Editor",
        role="editor",
    )
    tok = ctx.client.post(
        "/api/v1/auth/login",
        json={"email": "editor2@example.com", "password": "EditorPass123!"},
    ).json()["access_token"]

    es_mock = _mock_es_client()
    es_mock.indices.exists_alias.side_effect = ESConnectionError("ES unreachable")
    failing_es = ElasticsearchSearchManager(client=es_mock)

    from app.api.v1.features import get_search_indexer

    ctx.app.dependency_overrides[get_search_indexer] = lambda: failing_es

    # Feature write to PostGIS STILL succeeds even when Elasticsearch is unreachable
    resp = ctx.client.post(
        "/api/v1/features",
        headers={"Authorization": f"Bearer {tok}"},
        json={
            "name": "Resilient Feature",
            "category": "infra",
            "visibility": "public",
            "geometry": {"type": "Point", "coordinates": [77.61, 12.96]},
        },
    )
    assert resp.status_code == 201


async def test_es_search_query_builds_visibility_bbox_and_geo_distance_clauses() -> None:
    es_mock = _mock_es_client()
    es_mock.indices.exists_alias.return_value = True
    es_mock.search.return_value = {"hits": {"total": {"value": 0}, "hits": []}}

    manager = ElasticsearchSearchManager(client=es_mock)
    await manager.search(
        viewer_user_id=None,
        query_filter=SearchQueryFilter(
            q="harbor",
            category="port",
            bbox=BoundingBox(min_lon=77.5, min_lat=12.9, max_lon=77.7, max_lat=13.1),
            near=CoordinatePoint(lon=77.6, lat=13.0),
            radius_meters=5000.0,
        ),
    )

    call_kwargs = es_mock.search.await_args.kwargs
    bool_query = call_kwargs["query"]["bool"]
    assert bool_query["must"][0]["multi_match"]["query"] == "harbor"
    filters = bool_query["filter"]
    assert {"term": {"visibility": "public"}} in filters
    assert any("geo_shape" in f for f in filters)
    assert any("geo_distance" in f for f in filters)
