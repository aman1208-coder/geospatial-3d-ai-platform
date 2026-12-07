"""Routing orchestration service with OSRM primary adapter, explicit dev fallback, and caching."""

import logging
import uuid

from app.clients.redis_client import CacheManager
from app.clients.routing.base import RoutingProviderProtocol
from app.clients.routing.mock_adapter import DevMockRoutingAdapter
from app.config import settings
from app.core.exceptions import NotFoundError, UpstreamUnavailableError
from app.db.models.user import User, UserRole
from app.repositories.route_repo import SavedRouteRecord, SavedRouteRepositoryProtocol
from app.schemas.routing import (
    RouteComputeRequest,
    RouteComputeResponse,
    SavedRouteCreateRequest,
    SavedRouteResponse,
)

logger = logging.getLogger(__name__)


def saved_record_to_response(rec: SavedRouteRecord) -> SavedRouteResponse:
    return SavedRouteResponse(
        id=rec.id,
        user_id=rec.user_id,
        name=rec.name,
        profile=rec.profile,  # type: ignore[arg-type]
        objective=rec.objective,  # type: ignore[arg-type]
        origin=rec.origin,
        destination=rec.destination,
        waypoints=rec.waypoints,
        geometry=rec.geometry,
        distance_meters=rec.distance_meters,
        duration_seconds=rec.duration_seconds,
        provider=rec.provider,
        is_mock=rec.is_mock,
        created_at=rec.created_at,
    )


class RoutingService:
    def __init__(
        self,
        *,
        primary_provider: RoutingProviderProtocol,
        cache: CacheManager,
        route_repo: SavedRouteRepositoryProtocol,
        allow_dev_mock: bool | None = None,
        force_mock: bool | None = None,
    ) -> None:
        self._primary = primary_provider
        self._mock = DevMockRoutingAdapter()
        self._cache = cache
        self._repo = route_repo
        self._allow_dev_mock = (
            settings.routing_allow_dev_mock if allow_dev_mock is None else allow_dev_mock
        )
        self._force_mock = (
            (settings.routing_provider == "mock") if force_mock is None else force_mock
        )

    async def compute_route(self, payload: RouteComputeRequest) -> RouteComputeResponse:
        if self._force_mock:
            return await self._mock.compute_route(payload)

        cache_params = payload.model_dump(mode="json")
        cache_key = await self._cache.build_public_key(
            f"route:{self._primary.provider_name}", cache_params
        )
        cached = await self._cache.get_json(cache_key)
        if isinstance(cached, dict):
            cached["cached"] = True
            return RouteComputeResponse.model_validate(cached)

        try:
            computed = await self._primary.compute_route(payload)
        except UpstreamUnavailableError:
            if self._allow_dev_mock and settings.environment in ("development", "test"):
                logger.warning(
                    "Primary routing provider '%s' unavailable; using DevMockRoutingAdapter.",
                    self._primary.provider_name,
                )
                return await self._mock.compute_route(payload)
            raise

        await self._cache.set_json(
            cache_key,
            computed.model_dump(mode="json"),
            ttl_seconds=settings.cache_route_ttl_seconds,
        )
        return computed

    async def list_saved_routes(self, actor: User) -> list[SavedRouteResponse]:
        cache_key = await self._cache.build_user_key(actor.id, "saved_routes", {})
        cached = await self._cache.get_json(cache_key)
        if isinstance(cached, list):
            return [SavedRouteResponse.model_validate(item) for item in cached]

        rows = await self._repo.list_for_user(actor.id)
        items = [saved_record_to_response(r) for r in rows]
        await self._cache.set_json(
            cache_key,
            [it.model_dump(mode="json") for it in items],
            ttl_seconds=60,
        )
        return items

    async def save_computed_route(
        self, payload: SavedRouteCreateRequest, actor: User
    ) -> SavedRouteResponse:
        computed = await self.compute_route(payload.route_request)
        record = await self._repo.create(
            user_id=actor.id,
            name=payload.name,
            profile=computed.profile,
            objective=computed.objective,
            origin=computed.origin,
            destination=computed.destination,
            waypoints=computed.waypoints,
            geometry=computed.geometry.model_dump(),
            distance_meters=computed.distance_meters,
            duration_seconds=computed.duration_seconds,
            provider=computed.provider,
            is_mock=computed.is_mock,
        )
        await self._cache.bump_user_namespace(actor.id, "saved_routes")
        return saved_record_to_response(record)

    async def delete_saved_route(self, route_id: uuid.UUID, actor: User) -> None:
        existing = await self._repo.get_by_id(route_id)
        if existing is None:
            raise NotFoundError(f"Saved route '{route_id}' was not found.")
        if existing.user_id != actor.id and actor.role != UserRole.ADMIN.value:
            raise NotFoundError(f"Saved route '{route_id}' was not found.")
        await self._repo.delete(route_id)
        await self._cache.bump_user_namespace(existing.user_id, "saved_routes")
