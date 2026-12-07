"""Text and geospatial search endpoints backed by Elasticsearch."""

from typing import Literal

from fastapi import APIRouter, Depends, Query, Response

from app.api.v1.auth import get_cache_manager, get_optional_current_user
from app.api.v1.features import _parse_bbox_param
from app.clients.es_client import SearchBackendProtocol, es_search_manager
from app.clients.redis_client import CacheManager
from app.core.exceptions import ValidationAppError
from app.db.models.user import User
from app.schemas.common import CoordinatePoint
from app.schemas.search import SearchQueryFilter, SearchResponse
from app.services.search_service import SearchService

router = APIRouter(prefix="/search", tags=["search"])


def get_search_backend() -> SearchBackendProtocol:
    return es_search_manager


def get_search_service(
    backend: SearchBackendProtocol = Depends(get_search_backend),
    cache: CacheManager = Depends(get_cache_manager),
) -> SearchService:
    return SearchService(backend=backend, cache=cache)


@router.get("", response_model=SearchResponse)
async def search_geospatial_features(
    response: Response,
    q: str | None = Query(default=None, max_length=200),
    category: str | None = Query(default=None, max_length=80),
    geom_type: Literal["Point", "LineString", "Polygon"] | None = Query(default=None),
    bbox: str | None = Query(
        default=None,
        description="Bounding box: min_lon,min_lat,max_lon,max_lat",
    ),
    near_lon: float | None = Query(default=None, ge=-180.0, le=180.0),
    near_lat: float | None = Query(default=None, ge=-90.0, le=90.0),
    radius_meters: float | None = Query(default=None, gt=0.0, le=500_000.0),
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0, le=10_000),
    viewer: User | None = Depends(get_optional_current_user),
    service: SearchService = Depends(get_search_service),
) -> SearchResponse:
    if (near_lon is None) != (near_lat is None):
        raise ValidationAppError("near_lon and near_lat must be provided together.")

    near_pt = (
        CoordinatePoint(lon=near_lon, lat=near_lat)
        if near_lon is not None and near_lat is not None
        else None
    )
    parsed_bbox = _parse_bbox_param(bbox)

    response.headers["Cache-Control"] = (
        "private, no-store" if viewer is not None else "public, max-age=30"
    )
    return await service.search_features(
        viewer=viewer,
        query_filter=SearchQueryFilter(
            q=q,
            category=category,
            geom_type=geom_type,
            bbox=parsed_bbox,
            near=near_pt,
            radius_meters=radius_meters,
            limit=limit,
            offset=offset,
        ),
    )
