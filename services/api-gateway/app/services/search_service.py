"""Search and PostGIS-to-Elasticsearch re-indexing service with per-user cache isolation."""

from typing import Any

from app.clients.es_client import SearchBackendProtocol
from app.clients.redis_client import CacheManager
from app.config import settings
from app.core.exceptions import ValidationAppError
from app.db.models.user import User
from app.repositories.feature_repo import FeatureRepositoryProtocol
from app.schemas.search import ReindexSummaryResponse, SearchQueryFilter, SearchResponse


class SearchService:
    def __init__(
        self,
        backend: SearchBackendProtocol,
        cache: CacheManager,
    ) -> None:
        self._backend = backend
        self._cache = cache

    async def search_features(
        self,
        *,
        viewer: User | None,
        query_filter: SearchQueryFilter,
    ) -> SearchResponse:
        if query_filter.radius_meters is not None and query_filter.near is None:
            raise ValidationAppError(
                "radius_meters requires near coordinates (near_lon and near_lat)."
            )

        cache_params: dict[str, Any] = query_filter.model_dump(mode="json")
        if viewer is None:
            cache_key = await self._cache.build_public_key("search", cache_params)
        else:
            cache_key = await self._cache.build_user_key(viewer.id, "search", cache_params)

        cached_payload = await self._cache.get_json(cache_key)
        if isinstance(cached_payload, dict):
            cached_payload["cached"] = True
            return SearchResponse.model_validate(cached_payload)

        hits, total = await self._backend.search(
            viewer_user_id=viewer.id if viewer else None,
            query_filter=query_filter,
        )
        result = SearchResponse(
            query=query_filter.q,
            total=total,
            hits=hits,
            cached=False,
        )
        await self._cache.set_json(
            cache_key,
            result.model_dump(mode="json"),
            ttl_seconds=settings.cache_search_ttl_seconds,
        )
        return result

    async def reindex_all(self, repo: FeatureRepositoryProtocol) -> ReindexSummaryResponse:
        summary = await self._backend.reindex_from_repository(repo)
        await self._cache.bump_public_namespace("search")
        await self._cache.bump_public_namespace("features")
        return summary
