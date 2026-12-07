"""Routing computation and user-saved route endpoints."""

import uuid

from fastapi import APIRouter, Depends, Response, status

from app.api.v1.auth import get_cache_manager, get_current_user
from app.clients.redis_client import CacheManager
from app.clients.routing.base import RoutingProviderProtocol
from app.clients.routing.osrm_adapter import osrm_routing_adapter
from app.db.models.user import User
from app.db.session import get_db_session
from app.repositories.route_repo import (
    SavedRouteRepositoryProtocol,
    SqlAlchemySavedRouteRepository,
)
from app.schemas.routing import (
    RouteComputeRequest,
    RouteComputeResponse,
    SavedRouteCreateRequest,
    SavedRouteResponse,
)
from app.services.routing_service import RoutingService

router = APIRouter(prefix="/routing", tags=["routing"])


def get_routing_provider() -> RoutingProviderProtocol:
    return osrm_routing_adapter


def get_saved_route_repo(
    session=Depends(get_db_session),  # type: ignore[no-untyped-def]
) -> SavedRouteRepositoryProtocol:
    return SqlAlchemySavedRouteRepository(session)


def get_routing_service(
    provider: RoutingProviderProtocol = Depends(get_routing_provider),
    cache: CacheManager = Depends(get_cache_manager),
    route_repo: SavedRouteRepositoryProtocol = Depends(get_saved_route_repo),
) -> RoutingService:
    return RoutingService(
        primary_provider=provider,
        cache=cache,
        route_repo=route_repo,
    )


@router.post("/compute", response_model=RouteComputeResponse)
async def compute_route(
    payload: RouteComputeRequest,
    response: Response,
    service: RoutingService = Depends(get_routing_service),
) -> RouteComputeResponse:
    result = await service.compute_route(payload)
    response.headers["Cache-Control"] = "no-store" if result.is_mock else "public, max-age=60"
    return result


@router.get("/saved", response_model=list[SavedRouteResponse])
async def list_saved_routes(
    response: Response,
    actor: User = Depends(get_current_user),
    service: RoutingService = Depends(get_routing_service),
) -> list[SavedRouteResponse]:
    response.headers["Cache-Control"] = "private, no-store"
    return await service.list_saved_routes(actor)


@router.post(
    "/saved",
    response_model=SavedRouteResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_saved_route(
    payload: SavedRouteCreateRequest,
    response: Response,
    actor: User = Depends(get_current_user),
    service: RoutingService = Depends(get_routing_service),
) -> SavedRouteResponse:
    response.headers["Cache-Control"] = "private, no-store"
    return await service.save_computed_route(payload, actor)


@router.delete("/saved/{route_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_saved_route(
    route_id: uuid.UUID,
    actor: User = Depends(get_current_user),
    service: RoutingService = Depends(get_routing_service),
) -> Response:
    await service.delete_saved_route(route_id, actor)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
