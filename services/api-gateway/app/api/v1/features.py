"""REST endpoints for geospatial features CRUD and PostGIS spatial queries."""

import uuid
from typing import Literal

from fastapi import APIRouter, Depends, Query, Response, status

from app.api.v1.auth import get_cache_manager, get_current_user, get_optional_current_user
from app.clients.es_client import es_search_manager
from app.clients.redis_client import CacheManager
from app.core.exceptions import ValidationAppError
from app.db.models.user import User
from app.db.session import get_db_session
from app.repositories.feature_repo import (
    FeatureRepositoryProtocol,
    FeatureSpatialFilter,
    SqlAlchemyFeatureRepository,
)
from app.schemas.common import BoundingBox, CoordinatePoint
from app.schemas.feature import (
    FeatureCollectionResponse,
    FeatureCreateRequest,
    FeatureResponse,
    FeatureUpdateRequest,
    SpatialIntersectsRequest,
)
from app.services.feature_service import FeatureSearchIndexerProtocol, FeatureService

router = APIRouter(prefix="/features", tags=["features"])


def get_feature_repo(session=Depends(get_db_session)) -> FeatureRepositoryProtocol:  # type: ignore[no-untyped-def]
    return SqlAlchemyFeatureRepository(session)


def get_search_indexer() -> FeatureSearchIndexerProtocol:
    return es_search_manager


def get_feature_service(
    repo: FeatureRepositoryProtocol = Depends(get_feature_repo),
    cache: CacheManager = Depends(get_cache_manager),
    indexer: FeatureSearchIndexerProtocol = Depends(get_search_indexer),
) -> FeatureService:
    return FeatureService(repo=repo, cache=cache, indexer=indexer)


def _parse_bbox_param(bbox_raw: str | None) -> BoundingBox | None:
    if not bbox_raw:
        return None
    parts = [p.strip() for p in bbox_raw.split(",")]
    if len(parts) != 4:
        raise ValidationAppError(
            "bbox must contain 4 comma-separated floats: min_lon,min_lat,max_lon,max_lat"
        )
    try:
        vals = [float(p) for p in parts]
        return BoundingBox(min_lon=vals[0], min_lat=vals[1], max_lon=vals[2], max_lat=vals[3])
    except ValueError as exc:
        raise ValidationAppError(f"Invalid bbox parameter: {exc}") from exc


@router.get("", response_model=FeatureCollectionResponse)
async def list_features(
    response: Response,
    category: str | None = Query(default=None, max_length=80),
    geom_type: Literal["Point", "LineString", "Polygon"] | None = Query(default=None),
    visibility: Literal["public", "private"] | None = Query(default=None),
    bbox: str | None = Query(
        default=None,
        description="Bounding box: min_lon,min_lat,max_lon,max_lat in EPSG:4326",
    ),
    near_lon: float | None = Query(default=None, ge=-180.0, le=180.0),
    near_lat: float | None = Query(default=None, ge=-90.0, le=90.0),
    radius_meters: float | None = Query(default=None, gt=0.0, le=500_000.0),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0, le=10_000),
    viewer: User | None = Depends(get_optional_current_user),
    service: FeatureService = Depends(get_feature_service),
) -> FeatureCollectionResponse:
    if (near_lon is None) != (near_lat is None):
        raise ValidationAppError("near_lon and near_lat must be provided together.")
    near_pt = (
        CoordinatePoint(lon=near_lon, lat=near_lat)
        if near_lon is not None and near_lat is not None
        else None
    )
    parsed_bbox = _parse_bbox_param(bbox)

    response.headers["Cache-Control"] = (
        "private, no-store" if viewer is not None else "public, max-age=60"
    )
    return await service.list_features(
        viewer=viewer,
        spatial_filter=FeatureSpatialFilter(
            category=category,
            geom_type=geom_type,
            visibility=visibility,
            bbox=parsed_bbox,
            near=near_pt,
            radius_meters=radius_meters,
            limit=limit,
            offset=offset,
        ),
    )


@router.post("/intersects", response_model=FeatureCollectionResponse)
async def query_intersecting_features(
    payload: SpatialIntersectsRequest,
    response: Response,
    viewer: User | None = Depends(get_optional_current_user),
    service: FeatureService = Depends(get_feature_service),
) -> FeatureCollectionResponse:
    response.headers["Cache-Control"] = "private, no-store"
    return await service.list_features(
        viewer=viewer,
        spatial_filter=FeatureSpatialFilter(
            category=payload.category,
            intersects_geometry=payload.geometry.model_dump(),
            limit=payload.limit,
            offset=0,
        ),
    )


@router.get("/{feature_id}", response_model=FeatureResponse)
async def get_feature(
    feature_id: uuid.UUID,
    response: Response,
    viewer: User | None = Depends(get_optional_current_user),
    service: FeatureService = Depends(get_feature_service),
) -> FeatureResponse:
    item = await service.get_feature(feature_id, viewer)
    response.headers["Cache-Control"] = (
        "private, no-store" if item.visibility == "private" else "public, max-age=60"
    )
    return item


@router.post("", response_model=FeatureResponse, status_code=status.HTTP_201_CREATED)
async def create_feature(
    payload: FeatureCreateRequest,
    actor: User = Depends(get_current_user),
    service: FeatureService = Depends(get_feature_service),
) -> FeatureResponse:
    return await service.create_feature(payload, actor)


@router.patch("/{feature_id}", response_model=FeatureResponse)
async def update_feature(
    feature_id: uuid.UUID,
    payload: FeatureUpdateRequest,
    actor: User = Depends(get_current_user),
    service: FeatureService = Depends(get_feature_service),
) -> FeatureResponse:
    return await service.update_feature(feature_id, payload, actor)


@router.delete("/{feature_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_feature(
    feature_id: uuid.UUID,
    actor: User = Depends(get_current_user),
    service: FeatureService = Depends(get_feature_service),
) -> Response:
    await service.delete_feature(feature_id, actor)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
