"""PostGIS repository for user-owned saved routes."""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from geoalchemy2.shape import from_shape, to_shape
from shapely.geometry import Point, shape
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.saved_route import SavedRoute
from app.schemas.common import CoordinatePoint, shapely_to_geojson_dict


@dataclass
class SavedRouteRecord:
    id: uuid.UUID
    user_id: uuid.UUID
    name: str
    profile: str
    objective: str
    origin: CoordinatePoint
    destination: CoordinatePoint
    waypoints: list[CoordinatePoint]
    geometry: dict[str, Any]
    distance_meters: float
    duration_seconds: float
    provider: str
    is_mock: bool
    created_at: datetime


def _orm_to_saved_route(model: SavedRoute) -> SavedRouteRecord:
    orig_pt = to_shape(model.origin_geom)
    dest_pt = to_shape(model.destination_geom)
    line_geom = to_shape(model.route_geom)
    return SavedRouteRecord(
        id=model.id,
        user_id=model.user_id,
        name=model.name,
        profile=model.profile,
        objective=model.objective,
        origin=CoordinatePoint(lon=float(orig_pt.x), lat=float(orig_pt.y)),
        destination=CoordinatePoint(lon=float(dest_pt.x), lat=float(dest_pt.y)),
        waypoints=[CoordinatePoint.model_validate(wp) for wp in (model.waypoints or [])],
        geometry=shapely_to_geojson_dict(line_geom),
        distance_meters=model.distance_meters,
        duration_seconds=model.duration_seconds,
        provider=model.provider,
        is_mock=model.is_mock,
        created_at=model.created_at,
    )


class SavedRouteRepositoryProtocol(Protocol):
    async def list_for_user(self, user_id: uuid.UUID) -> list[SavedRouteRecord]: ...
    async def get_by_id(self, route_id: uuid.UUID) -> SavedRouteRecord | None: ...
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
    ) -> SavedRouteRecord: ...
    async def delete(self, route_id: uuid.UUID) -> bool: ...


class SqlAlchemySavedRouteRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def list_for_user(self, user_id: uuid.UUID) -> list[SavedRouteRecord]:
        stmt = (
            select(SavedRoute)
            .where(SavedRoute.user_id == user_id)
            .order_by(SavedRoute.created_at.desc())
        )
        rows = (await self._session.execute(stmt)).scalars().all()
        return [_orm_to_saved_route(r) for r in rows]

    async def get_by_id(self, route_id: uuid.UUID) -> SavedRouteRecord | None:
        res = await self._session.execute(select(SavedRoute).where(SavedRoute.id == route_id))
        row = res.scalar_one_or_none()
        return _orm_to_saved_route(row) if row is not None else None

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
        now = datetime.now(UTC)
        entity = SavedRoute(
            id=uuid.uuid4(),
            user_id=user_id,
            name=name,
            profile=profile,
            objective=objective,
            origin_geom=from_shape(Point(origin.lon, origin.lat), srid=4326),
            destination_geom=from_shape(Point(destination.lon, destination.lat), srid=4326),
            waypoints=[wp.model_dump() for wp in waypoints],
            route_geom=from_shape(shape(geometry), srid=4326),
            distance_meters=distance_meters,
            duration_seconds=duration_seconds,
            provider=provider,
            is_mock=is_mock,
            metadata_json={},
            created_at=now,
        )
        self._session.add(entity)
        await self._session.commit()
        await self._session.refresh(entity)
        return _orm_to_saved_route(entity)

    async def delete(self, route_id: uuid.UUID) -> bool:
        res = await self._session.execute(select(SavedRoute).where(SavedRoute.id == route_id))
        entity = res.scalar_one_or_none()
        if entity is None:
            return False
        await self._session.delete(entity)
        await self._session.commit()
        return True
