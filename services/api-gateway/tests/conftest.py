"""Shared pytest fixtures, Shapely-backed repositories, and FakeRedis wiring for API Gateway."""

import uuid
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime
from typing import Any

import fakeredis.aioredis
import pytest
from fastapi.testclient import TestClient
from shapely.geometry import box, shape

from app.api.v1.auth import get_cache_manager, get_user_repo
from app.api.v1.features import get_feature_repo, get_search_indexer
from app.api.v1.jobs import (
    get_job_repo,
    get_queue_publisher,
    get_storage_adapter,
    get_upload_rate_limiter,
)
from app.api.v1.routing import get_routing_provider, get_saved_route_repo
from app.api.v1.search import get_search_backend
from app.clients.queue_client import ArqJobQueuePublisher
from app.clients.redis_client import CacheManager
from app.clients.routing.mock_adapter import DevMockRoutingAdapter, haversine_meters
from app.clients.s3_client import SignedAssetDelivery
from app.core.exceptions import ConflictError
from app.core.rate_limiter import UploadRateLimiter
from app.db.models.reconstruction import TERMINAL_JOB_STATUSES
from app.db.models.user import User, UserRole
from app.main import create_app
from app.repositories.feature_repo import FeatureRecord, FeatureSpatialFilter
from app.repositories.job_repo import ArtifactRecord, DeadLetterRecord, JobRecord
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


class InMemoryStorageAdapter:
    def __init__(self, cdn_public_base_url: str | None = None) -> None:
        self.objects: dict[tuple[str, str], dict[str, Any]] = {}
        self.cdn_public_base_url = cdn_public_base_url

    async def put_bytes(
        self,
        *,
        bucket: str,
        key: str,
        data: bytes,
        content_type: str,
        metadata: dict[str, str] | None = None,
        is_public: bool = False,
    ) -> None:
        self.objects[(bucket, key)] = {
            "data": data,
            "content_type": content_type,
            "metadata": dict(metadata or {}),
            "is_public": is_public,
        }

    async def delete_object(self, *, bucket: str, key: str) -> None:
        self.objects.pop((bucket, key), None)

    async def generate_delivery_url(
        self,
        *,
        bucket: str,
        key: str,
        filename: str,
        sha256: str,
        is_public: bool,
    ) -> SignedAssetDelivery:
        if is_public and self.cdn_public_base_url:
            base = self.cdn_public_base_url.rstrip("/")
            return SignedAssetDelivery(
                url=f"{base}/{key}?v={sha256[:12]}",
                expires_in_seconds=None,
                cache_control="public, max-age=31536000, immutable",
                delivery_mode="cdn_public",
            )
        ttl = 3600 if is_public else 300
        cache_hdr = "public, max-age=3600" if is_public else "private, no-store"
        return SignedAssetDelivery(
            url=f"http://minio.local/{bucket}/{key}?X-Amz-Expires={ttl}&file={filename}",
            expires_in_seconds=ttl,
            cache_control=cache_hdr,
            delivery_mode="presigned_public" if is_public else "presigned_private",
        )


class InMemoryJobRepo:
    def __init__(self) -> None:
        self.jobs: dict[uuid.UUID, JobRecord] = {}
        self.dlq: dict[uuid.UUID, DeadLetterRecord] = {}

    async def get_by_id(self, job_id: uuid.UUID) -> JobRecord | None:
        return self.jobs.get(job_id)

    async def get_by_idempotency_key(
        self, owner_id: uuid.UUID, idempotency_key: str
    ) -> JobRecord | None:
        for j in self.jobs.values():
            if j.owner_id == owner_id and j.idempotency_key == idempotency_key:
                return j
        return None

    async def count_active_for_user(self, owner_id: uuid.UUID) -> int:
        return sum(
            1
            for j in self.jobs.values()
            if j.owner_id == owner_id and j.status in ("queued", "running")
        )

    async def create(
        self,
        *,
        job_id: uuid.UUID,
        owner_id: uuid.UUID,
        feature_id: uuid.UUID | None,
        name: str,
        visibility: str,
        idempotency_key: str | None,
        request_hash: str,
        source_bucket: str,
        source_key: str,
        source_size_bytes: int,
        source_sha256: str,
        image_count: int,
        has_colmap_poses: bool,
        max_retries: int,
        timeout_seconds: int,
        params: dict[str, Any],
    ) -> JobRecord:
        now = datetime.now(UTC)
        rec = JobRecord(
            id=job_id,
            owner_id=owner_id,
            feature_id=feature_id,
            name=name,
            visibility=visibility,
            status="queued",
            stage="queued",
            progress_percent=0,
            idempotency_key=idempotency_key,
            request_hash=request_hash,
            input_format="images_zip",
            source_bucket=source_bucket,
            source_key=source_key,
            source_size_bytes=source_size_bytes,
            source_sha256=source_sha256,
            image_count=image_count,
            has_colmap_poses=has_colmap_poses,
            pipeline_engine="nerfstudio-splatfacto",
            pipeline_version="pending",
            is_mock=False,
            attempt_count=0,
            max_retries=max_retries,
            timeout_seconds=timeout_seconds,
            cancel_requested=False,
            error_code=None,
            error_message=None,
            params=dict(params),
            metrics={},
            queued_at=now,
            started_at=None,
            completed_at=None,
            updated_at=now,
            artifacts=[],
        )
        self.jobs[job_id] = rec
        return rec

    async def list_for_user(
        self,
        *,
        owner_id: uuid.UUID,
        status: str | None,
        limit: int,
        offset: int,
    ) -> tuple[list[JobRecord], int]:
        matched = [
            j
            for j in self.jobs.values()
            if j.owner_id == owner_id and (status is None or j.status == status)
        ]
        matched.sort(key=lambda r: r.queued_at, reverse=True)
        return matched[offset : offset + limit], len(matched)

    async def mark_cancelled_or_request_cancel(self, job_id: uuid.UUID) -> JobRecord | None:
        j = self.jobs.get(job_id)
        if j is None:
            return None
        if j.status in TERMINAL_JOB_STATUSES:
            raise ConflictError(f"Job '{job_id}' is already in terminal state '{j.status}'.")
        now = datetime.now(UTC)
        j.cancel_requested = True
        if j.status == "queued":
            j.status = "cancelled"
            j.stage = "cancelled"
            j.completed_at = now
        else:
            j.stage = "cancelling"
        j.updated_at = now
        return j

    async def mark_queue_failure(
        self, job_id: uuid.UUID, error_code: str, error_message: str
    ) -> None:
        j = self.jobs.get(job_id)
        if j:
            j.status = "failed"
            j.error_code = error_code
            j.error_message = error_message
            j.completed_at = datetime.now(UTC)

    async def list_dead_letters(self, *, unreviewed_only: bool = False) -> list[DeadLetterRecord]:
        items = list(self.dlq.values())
        if unreviewed_only:
            items = [d for d in items if d.reviewed_at is None]
        return items

    async def requeue_from_dead_letter(
        self,
        *,
        job_id: uuid.UUID,
        admin_id: uuid.UUID,
        resolution_notes: str,
    ) -> JobRecord | None:
        j = self.jobs.get(job_id)
        if j is None:
            return None
        if j.status != "failed":
            raise ConflictError(f"Only failed jobs can be re-queued (current: '{j.status}').")
        now = datetime.now(UTC)
        if job_id in self.dlq:
            self.dlq[job_id].reviewed_at = now
            self.dlq[job_id].reviewed_by = admin_id
            self.dlq[job_id].resolution_notes = resolution_notes
        j.status = "queued"
        j.stage = "requeued_by_admin"
        j.progress_percent = 0
        j.error_code = None
        j.error_message = None
        j.cancel_requested = False
        j.completed_at = None
        j.updated_at = now
        return j

    async def get_metrics_snapshot(self) -> dict[str, Any]:
        counts = {"queued": 0, "running": 0, "succeeded": 0, "failed": 0, "cancelled": 0}
        durations: list[float] = []
        for j in self.jobs.values():
            counts[j.status] = counts.get(j.status, 0) + 1
            if j.started_at and j.completed_at:
                durations.append(max(0.0, (j.completed_at - j.started_at).total_seconds()))
        durations.sort()
        unrev = sum(1 for d in self.dlq.values() if d.reviewed_at is None)
        return {
            "jobs_by_status": counts,
            "dlq_unreviewed_count": unrev,
            "duration_seconds": {
                "completed_jobs": len(durations),
                "avg_seconds": round(sum(durations) / len(durations), 3) if durations else 0.0,
                "p95_seconds": round(durations[-1], 3) if durations else 0.0,
                "max_seconds": round(durations[-1], 3) if durations else 0.0,
            },
        }


def make_test_artifact(
    job_id: uuid.UUID, *, artifact_type: str = "splat", is_mock: bool = True
) -> ArtifactRecord:
    return ArtifactRecord(
        id=uuid.uuid4(),
        job_id=job_id,
        artifact_type=artifact_type,
        bucket="3dgs-assets",
        object_key=f"outputs/{job_id}/scene.{artifact_type}",
        content_type="application/octet-stream",
        size_bytes=4096,
        sha256="ab" * 32,
        gaussian_count=128,
        pipeline_engine="cpu-mock-splatfacto" if is_mock else "nerfstudio-splatfacto",
        pipeline_version="0.1.0-cpu-mock" if is_mock else "nerfstudio-1.1-gsplat-cu124",
        is_mock=is_mock,
        created_at=datetime.now(UTC),
    )


class TestContext:
    __test__ = False

    def __init__(self) -> None:
        self.fake_server = fakeredis.FakeServer()
        # Separate FakeRedis client instances backed by one shared FakeServer prevent
        # cross-event-loop Queue binding between pytest's loop and TestClient's portal loop.
        app_redis = fakeredis.aioredis.FakeRedis(server=self.fake_server, decode_responses=True)
        self.fake_redis = fakeredis.aioredis.FakeRedis(
            server=self.fake_server, decode_responses=True
        )
        self.cache = CacheManager(redis_client=app_redis)
        self.user_repo = InMemoryUserRepo()
        self.feature_repo = InMemoryFeatureRepo()
        self.search_backend = InMemorySearchBackend()
        self.route_repo = InMemorySavedRouteRepo()
        self.routing_provider: Any = DevMockRoutingAdapter()
        self.job_repo = InMemoryJobRepo()
        self.storage_adapter = InMemoryStorageAdapter()
        self.queue_publisher = ArqJobQueuePublisher(redis_override=app_redis)
        self.rate_limiter = UploadRateLimiter(cache=self.cache, hourly_limit=10)

        self.app = create_app()
        self.app.dependency_overrides[get_cache_manager] = lambda: self.cache
        self.app.dependency_overrides[get_user_repo] = lambda: self.user_repo
        self.app.dependency_overrides[get_feature_repo] = lambda: self.feature_repo
        self.app.dependency_overrides[get_search_indexer] = lambda: self.search_backend
        self.app.dependency_overrides[get_search_backend] = lambda: self.search_backend
        self.app.dependency_overrides[get_saved_route_repo] = lambda: self.route_repo
        self.app.dependency_overrides[get_routing_provider] = lambda: self.routing_provider
        self.app.dependency_overrides[get_job_repo] = lambda: self.job_repo
        self.app.dependency_overrides[get_storage_adapter] = lambda: self.storage_adapter
        self.app.dependency_overrides[get_queue_publisher] = lambda: self.queue_publisher
        self.app.dependency_overrides[get_upload_rate_limiter] = lambda: self.rate_limiter
        self.client = TestClient(self.app)


@pytest.fixture()
def ctx() -> Iterator[TestContext]:
    instance = TestContext()
    with instance.client:
        yield instance
