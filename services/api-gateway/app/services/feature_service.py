"""Geospatial feature domain service with RBAC, per-user Redis cache isolation, and ES sync."""

import logging
import uuid
from datetime import UTC, datetime
from typing import Any, Protocol

from app.clients.redis_client import CacheManager
from app.config import settings
from app.core.exceptions import AuthorizationError, NotFoundError, ValidationAppError
from app.db.models.user import User, UserRole
from app.repositories.feature_repo import (
    FeatureRecord,
    FeatureRepositoryProtocol,
    FeatureSpatialFilter,
)
from app.schemas.feature import (
    FeatureCollectionResponse,
    FeatureCreateRequest,
    FeatureResponse,
    FeatureUpdateRequest,
)

logger = logging.getLogger(__name__)


class FeatureSearchIndexerProtocol(Protocol):
    async def index_feature(self, record: FeatureRecord) -> bool: ...
    async def remove_feature(self, feature_id: uuid.UUID) -> bool: ...


def record_to_response(record: FeatureRecord) -> FeatureResponse:
    return FeatureResponse(
        id=record.id,
        owner_id=record.owner_id,
        name=record.name,
        description=record.description,
        category=record.category,
        visibility=record.visibility,  # type: ignore[arg-type]
        geom_type=record.geom_type,  # type: ignore[arg-type]
        geometry=record.geometry,
        properties=record.properties,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


class FeatureService:
    def __init__(
        self,
        repo: FeatureRepositoryProtocol,
        cache: CacheManager,
        indexer: FeatureSearchIndexerProtocol | None = None,
    ) -> None:
        self._repo = repo
        self._cache = cache
        self._indexer = indexer

    async def list_features(
        self,
        *,
        viewer: User | None,
        spatial_filter: FeatureSpatialFilter,
    ) -> FeatureCollectionResponse:
        if viewer is None and spatial_filter.visibility == "private":
            raise AuthorizationError("Authentication is required to query private features.")

        if (spatial_filter.near is None) != (spatial_filter.radius_meters is None):
            raise ValidationAppError(
                "Both near coordinates (near_lon, near_lat) and radius_meters "
                "must be provided together."
            )

        cache_params: dict[str, Any] = {
            "category": spatial_filter.category,
            "geom_type": spatial_filter.geom_type,
            "visibility": spatial_filter.visibility,
            "bbox": spatial_filter.bbox.model_dump() if spatial_filter.bbox else None,
            "near": spatial_filter.near.model_dump() if spatial_filter.near else None,
            "radius_meters": spatial_filter.radius_meters,
            "intersects": spatial_filter.intersects_geometry,
            "limit": spatial_filter.limit,
            "offset": spatial_filter.offset,
        }

        if viewer is None:
            cache_key = await self._cache.build_public_key("features", cache_params)
            ttl = settings.cache_default_ttl_seconds
        else:
            cache_key = await self._cache.build_user_key(viewer.id, "features", cache_params)
            ttl = min(60, settings.cache_default_ttl_seconds)

        cached_payload = await self._cache.get_json(cache_key)
        if isinstance(cached_payload, dict):
            cached_payload["cached"] = True
            return FeatureCollectionResponse.model_validate(cached_payload)

        records, total = await self._repo.query(
            viewer_user_id=viewer.id if viewer else None,
            spatial_filter=spatial_filter,
        )
        result = FeatureCollectionResponse(
            total=total,
            items=[record_to_response(r) for r in records],
            cached=False,
        )
        await self._cache.set_json(cache_key, result.model_dump(mode="json"), ttl_seconds=ttl)
        return result

    async def get_feature(self, feature_id: uuid.UUID, viewer: User | None) -> FeatureResponse:
        record = await self._repo.get_by_id(feature_id)
        if record is None:
            raise NotFoundError(f"Feature '{feature_id}' was not found.")
        if record.visibility == "private":
            if viewer is None or (
                record.owner_id != viewer.id and viewer.role != UserRole.ADMIN.value
            ):
                # Do not leak private feature existence to unauthorized callers
                raise NotFoundError(f"Feature '{feature_id}' was not found.")
        return record_to_response(record)

    async def create_feature(self, payload: FeatureCreateRequest, actor: User) -> FeatureResponse:
        if payload.visibility == "public" and actor.role not in (
            UserRole.EDITOR.value,
            UserRole.ADMIN.value,
        ):
            raise AuthorizationError(
                "Only 'editor' or 'admin' roles may publish public geospatial features."
            )

        record = await self._repo.create(
            owner_id=actor.id,
            name=payload.name,
            description=payload.description,
            category=payload.category,
            visibility=payload.visibility,
            geometry=payload.geometry.model_dump(),
            properties=payload.properties,
        )
        await self._invalidate_caches(
            owner_id=record.owner_id, touches_public=(record.visibility == "public")
        )
        await self._sync_to_search(record)
        return record_to_response(record)

    async def update_feature(
        self,
        feature_id: uuid.UUID,
        payload: FeatureUpdateRequest,
        actor: User,
    ) -> FeatureResponse:
        existing = await self._repo.get_by_id(feature_id)
        if existing is None:
            raise NotFoundError(f"Feature '{feature_id}' was not found.")

        is_owner = existing.owner_id == actor.id
        is_admin = actor.role == UserRole.ADMIN.value
        is_editor = actor.role == UserRole.EDITOR.value

        if existing.visibility == "private" and not (is_owner or is_admin):
            raise NotFoundError(f"Feature '{feature_id}' was not found.")
        if existing.visibility == "public" and not (is_admin or (is_editor and is_owner)):
            raise AuthorizationError("Not authorized to modify this public feature.")

        target_visibility = payload.visibility or existing.visibility
        if target_visibility == "public" and not (is_editor or is_admin):
            raise AuthorizationError(
                "Only 'editor' or 'admin' roles may set feature visibility to public."
            )

        updated = await self._repo.update(
            feature_id,
            name=payload.name,
            description=payload.description,
            category=payload.category,
            visibility=payload.visibility,
            geometry=payload.geometry.model_dump() if payload.geometry is not None else None,
            properties=payload.properties,
        )
        if updated is None:
            raise NotFoundError(f"Feature '{feature_id}' was not found.")

        touches_public = existing.visibility == "public" or updated.visibility == "public"
        await self._invalidate_caches(owner_id=updated.owner_id, touches_public=touches_public)
        await self._sync_to_search(updated)
        return record_to_response(updated)

    async def delete_feature(self, feature_id: uuid.UUID, actor: User) -> None:
        existing = await self._repo.get_by_id(feature_id)
        if existing is None:
            raise NotFoundError(f"Feature '{feature_id}' was not found.")

        is_owner = existing.owner_id == actor.id
        is_admin = actor.role == UserRole.ADMIN.value
        is_editor = actor.role == UserRole.EDITOR.value

        if existing.visibility == "private" and not (is_owner or is_admin):
            raise NotFoundError(f"Feature '{feature_id}' was not found.")
        if existing.visibility == "public" and not (is_admin or (is_editor and is_owner)):
            raise AuthorizationError("Not authorized to delete this public feature.")

        await self._repo.delete(feature_id)
        await self._invalidate_caches(
            owner_id=existing.owner_id, touches_public=(existing.visibility == "public")
        )
        if self._indexer is not None:
            await self._indexer.remove_feature(feature_id)

    async def _invalidate_caches(self, *, owner_id: uuid.UUID, touches_public: bool) -> None:
        await self._cache.bump_user_namespace(owner_id, "features")
        await self._cache.bump_user_namespace(owner_id, "search")
        if touches_public:
            await self._cache.bump_public_namespace("features")
            await self._cache.bump_public_namespace("search")

    async def _sync_to_search(self, record: FeatureRecord) -> None:
        if self._indexer is None:
            return
        indexed = await self._indexer.index_feature(record)
        if indexed:
            try:
                await self._repo.mark_es_indexed([record.id], datetime.now(UTC))
            except Exception as exc:
                logger.warning("Could not stamp es_indexed_at for '%s': %s", record.id, exc)
