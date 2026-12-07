"""Shared pytest fixtures, Shapely-backed repositories, and FakeRedis wiring for API Gateway."""

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import fakeredis.aioredis
import pytest
from fastapi.testclient import TestClient
from shapely.geometry import box, shape

from app.api.v1.auth import get_cache_manager, get_user_repo
from app.api.v1.features import get_feature_repo, get_search_indexer
from app.api.v1.routing import get_routing_provider, get_saved_route_repo
from app.api.v1.search import get_search_backend
from app.clients.redis_client import CacheManager
from app.clients.routing.mock_adapter import DevMockRoutingAdapter, haversine_meters
from app.db.models.user import User, UserRole
from app.main import create_app
from app.repositories.feature_repo import FeatureRecord, FeatureSpatialFilter
from app.repositories.route_repo import SavedRouteRecord
from app.schemas.common import CoordinatePoint
from app.schemas.search import ReindexSummaryResponse, SearchHitItem, SearchQueryFilter


class InMemoryUserRepo:
    def __init__(self) -> None:
        self.users: dict[uuid.UUID, User] = {}

    async def get_by_id(self, user_id: uuid.UUID) -> User | None:
        return self.users.get(user_id)

    async def get_by_email(self, email: str) -> User | None:
        lower = email.lower()
        for u in self.users.values():
            if u.email == lower:
                return u
        return None

    async def create(
        self,
        *,
        email: str,
        hashed_password: str,
        full_name: str,
        role: str = UserRole.VIEWER.value,
    ) -> User:
        now = datetime.now(UTC)
        user = User(
            id=uuid.uuid4(),
            email=email.lower(),
            hashed_password=hashed_password,
            full_name=full_name,
            role=role,
            is_active=True,
            created_at=now,
            updated_at=now,
        )
        self.users[user.id] = user
        return user

    async def update_role(self, user_id: uuid.UUID, role: str) -> User | None:
        user = self.users.get(user_id)
        if user is None:
            return None
        user.role = role
        user.updated_at = datetime.now(UTC)
        return user


class InMemoryFeatureRepo:
    """Shapely-backed repository matching PostGIS visibility and spatial semantics."""

    def __init__(self) -> None:
        self.records: dict[uuid.UUID, FeatureRecord] = {}

    async def get_by_id(self, feature_id: uuid.UUID) -> FeatureRecord | None:
        return self.records.get(feature_id)

    async def create(
        self,
        *,
        owner_id: uuid.UUID,
        name: str,
        description: str | None,
        category: str,
        visibility: str,
        geometry: dict[str, Any],
        properties: dict[str, Any],
    ) -> FeatureRecord:
        now = datetime.now(UTC)
        rec = FeatureRecord(
            id=uuid.uuid4(),
            owner_id=owner_id,
            name=name,
            description=description,
            category=category,
            visibility=visibility,
            geom_type=str(geometry["type"]),
            geometry=geometry,
            properties=dict(properties),
            es_indexed_at=None,
            created_at=now,
            updated_at=now,
        )
        self.records[rec.id] = rec
        return rec

    async def update(
        self,
        feature_id: uuid.UUID,
        *,
        name: str | None = None,
        description: str | None = None,
        category: str | None = None,
        visibility: str | None = None,
        geometry: dict[str, Any] | None = None,
        properties: dict[str, Any] | None = None,
    ) -> FeatureRecord | None:
        rec = self.records.get(feature_id)
        if rec is None:
            return None
        if name is not None:
            rec.name = name
        if description is not None:
            rec.description = description
        if category is not None:
            rec.category = category
        if visibility is not None:
            rec.visibility = visibility
        if geometry is not None:
            rec.geometry = geometry
            rec.geom_type = str(geometry["type"])
        if properties is not None:
            rec.properties = dict(properties)
        rec.es_indexed_at = None
        rec.updated_at = datetime.now(UTC)
        return rec

    async def delete(self, feature_id: uuid.UUID) -> bool:
        return self.records.pop(feature_id, None) is not None

    async def query(
        self,
        *,
        viewer_user_id: uuid.UUID | None,
        spatial_filter: FeatureSpatialFilter,
    ) -> tuple[list[FeatureRecord], int]:
        matched: list[FeatureRecord] = []
        bbox_geom = (
            box(
                spatial_filter.bbox.min_lon,
                spatial_filter.bbox.min_lat,
                spatial_filter.bbox.max_lon,
                spatial_filter.bbox.max_lat,
            )
            if spatial_filter.bbox
            else None
        )
        inter_geom = (
            shape(spatial_filter.intersects_geometry)
            if spatial_filter.intersects_geometry
            else None
        )

        for rec in self.records.values():
            if viewer_user_id is None:
                if rec.visibility != "public":
                    continue
            else:
                if spatial_filter.visibility == "private":
                    if not (rec.visibility == "private" and rec.owner_id == viewer_user_id):
                        continue
                elif spatial_filter.visibility == "public":
                    if rec.visibility != "public":
                        continue
                else:
                    if not (rec.visibility == "public" or rec.owner_id == viewer_user_id):
                        continue

            if spatial_filter.category and rec.category != spatial_filter.category:
                continue
            if spatial_filter.geom_type and rec.geom_type != spatial_filter.geom_type:
                continue

            geom_obj = shape(rec.geometry)
            if bbox_geom is not None and not geom_obj.intersects(bbox_geom):
                continue
            if inter_geom is not None and not geom_obj.intersects(inter_geom):
                continue
            if spatial_filter.near is not None and spatial_filter.radius_meters is not None:
                rep_pt = geom_obj.representative_point()
                dist = haversine_meters(
                    spatial_filter.near,
                    CoordinatePoint(lon=float(rep_pt.x), lat=float(rep_pt.y)),
                )
                if dist > spatial_filter.radius_meters:
                    continue

            matched.append(rec)

        matched.sort(key=lambda r: r.created_at, reverse=True)
        total = len(matched)
        sliced = matched[spatial_filter.offset : spatial_filter.offset + spatial_filter.limit]
        return sliced, total

    async def mark_es_indexed(self, feature_ids: list[uuid.UUID], indexed_at: datetime) -> None:
        for fid in feature_ids:
            if fid in self.records:
                self.records[fid].es_indexed_at = indexed_at

    async def iter_all_batches(self, batch_size: int = 250) -> AsyncIterator[list[FeatureRecord]]:
        items = list(self.records.values())
        for idx in range(0, len(items), batch_size):
            yield items[idx : idx + batch_size]


class InMemorySearchBackend:
    def __init__(self) -> None:
        self.docs: dict[uuid.UUID, FeatureRecord] = {}

    async def index_feature(self, record: FeatureRecord) -> bool:
        self.docs[record.id] = record
        return True

    async def remove_feature(self, feature_id: uuid.UUID) -> bool:
        self.docs.pop(feature_id, None)
        return True

    async def search(
        self,
        *,
        viewer_user_id: uuid.UUID | None,
        query_filter: SearchQueryFilter,
    ) -> tuple[list[SearchHitItem], int]:
        hits: list[SearchHitItem] = []
        q_lower = query_filter.q.strip().lower() if query_filter.q else None
        bbox_geom = (
            box(
                query_filter.bbox.min_lon,
                query_filter.bbox.min_lat,
                query_filter.bbox.max_lon,
                query_filter.bbox.max_lat,
            )
            if query_filter.bbox
            else None
        )

        for rec in self.docs.values():
            if viewer_user_id is None and rec.visibility != "public":
                continue
            if viewer_user_id is not None and not (
                rec.visibility == "public" or rec.owner_id == viewer_user_id
            ):
                continue
            if query_filter.category and rec.category != query_filter.category:
                continue
            if query_filter.geom_type and rec.geom_type != query_filter.geom_type:
                continue

            if q_lower:
                haystack = f"{rec.name} {rec.description or ''} {rec.category}".lower()
                if q_lower not in haystack:
                    continue

            geom_obj = shape(rec.geometry)
            if bbox_geom is not None and not geom_obj.intersects(bbox_geom):
                continue

            rep = geom_obj.representative_point()
            centroid = CoordinatePoint(lon=float(rep.x), lat=float(rep.y))
            dist_m: float | None = None
            if query_filter.near is not None:
                dist_m = round(haversine_meters(query_filter.near, centroid), 2)
                if query_filter.radius_meters is not None and dist_m > query_filter.radius_meters:
                    continue

            hits.append(
                SearchHitItem(
                    id=rec.id,
                    owner_id=rec.owner_id,
                    name=rec.name,
                    description=rec.description,
                    category=rec.category,
                    visibility=rec.visibility,  # type: ignore[arg-type]
                    geom_type=rec.geom_type,  # type: ignore[arg-type]
                    centroid=centroid,
                    geometry=rec.geometry,
                    properties=rec.properties,
                    score=1.0,
                    distance_meters=dist_m,
                )
            )

        if query_filter.near is not None:
            hits.sort(key=lambda h: h.distance_meters or 0.0)
        total = len(hits)
        return hits[query_filter.offset : query_filter.offset + query_filter.limit], total

    async def reindex_from_repository(
        self,
        repo: InMemoryFeatureRepo,  # type: ignore[override]
    ) -> ReindexSummaryResponse:
        self.docs.clear()
        count = 0
        async for batch in repo.iter_all_batches():
            ids: list[uuid.UUID] = []
            for rec in batch:
                self.docs[rec.id] = rec
                ids.append(rec.id)
                count += 1
            await repo.mark_es_indexed(ids, datetime.now(UTC))
        return ReindexSummaryResponse(
            status="completed",
            alias="geo_platform_features",
            new_index="geo_platform_features_test_v2",
            indexed_count=count,
            removed_indices=["geo_platform_features_v1"],
        )


class InMemorySavedRouteRepo:
    def __init__(self) -> None:
        self.routes: dict[uuid.UUID, SavedRouteRecord] = {}

    async def list_for_user(self, user_id: uuid.UUID) -> list[SavedRouteRecord]:
        return [r for r in self.routes.values() if r.user_id == user_id]

    async def get_by_id(self, route_id: uuid.UUID) -> SavedRouteRecord | None:
        return self.routes.get(route_id)

    async def create(
        self,
        *,
        user_id: uuid.UUID,
        name: str,
        profile: str,
        objective: str,
        origin: CoordinatePoint,
        destination: CoordinatePoint,
        waypoints: list[CoordinatePoint],
        geometry: dict[str, Any],
        distance_meters: float,
        duration_seconds: float,
        provider: str,
        is_mock: bool,
    ) -> SavedRouteRecord:
        rec = SavedRouteRecord(
            id=uuid.uuid4(),
            user_id=user_id,
            name=name,
            profile=profile,
            objective=objective,
            origin=origin,
            destination=destination,
            waypoints=waypoints,
            geometry=geometry,
            distance_meters=distance_meters,
            duration_seconds=duration_seconds,
            provider=provider,
            is_mock=is_mock,
            created_at=datetime.now(UTC),
        )
        self.routes[rec.id] = rec
        return rec

    async def delete(self, route_id: uuid.UUID) -> bool:
        return self.routes.pop(route_id, None) is not None


class TestContext:
    __test__ = False

    def __init__(self) -> None:
        self.fake_redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
        self.cache = CacheManager(redis_client=self.fake_redis)
        self.user_repo = InMemoryUserRepo()
        self.feature_repo = InMemoryFeatureRepo()
        self.search_backend = InMemorySearchBackend()
        self.route_repo = InMemorySavedRouteRepo()
        self.routing_provider: Any = DevMockRoutingAdapter()

        self.app = create_app()
        self.app.dependency_overrides[get_cache_manager] = lambda: self.cache
        self.app.dependency_overrides[get_user_repo] = lambda: self.user_repo
        self.app.dependency_overrides[get_feature_repo] = lambda: self.feature_repo
        self.app.dependency_overrides[get_search_indexer] = lambda: self.search_backend
        self.app.dependency_overrides[get_search_backend] = lambda: self.search_backend
        self.app.dependency_overrides[get_saved_route_repo] = lambda: self.route_repo
        self.app.dependency_overrides[get_routing_provider] = lambda: self.routing_provider
        self.client = TestClient(self.app)


@pytest.fixture()
def ctx() -> TestContext:
    return TestContext()
