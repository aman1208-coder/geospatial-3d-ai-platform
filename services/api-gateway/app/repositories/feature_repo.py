"""PostGIS geospatial feature repository supporting Point, LineString, and Polygon queries."""

import json
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from geoalchemy2 import Geography
from geoalchemy2.shape import from_shape, to_shape
from shapely.geometry import shape
from sqlalchemy import cast, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.geo_feature import GeoFeature
from app.schemas.common import BoundingBox, CoordinatePoint, shapely_to_geojson_dict


@dataclass
class FeatureRecord:
    id: uuid.UUID
    owner_id: uuid.UUID
    name: str
    description: str | None
    category: str
    visibility: str
    geom_type: str
    geometry: dict[str, Any]
    properties: dict[str, Any]
    es_indexed_at: datetime | None
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class FeatureSpatialFilter:
    category: str | None = None
    geom_type: str | None = None
    visibility: str | None = None
    bbox: BoundingBox | None = None
    near: CoordinatePoint | None = None
    radius_meters: float | None = None
    intersects_geometry: dict[str, Any] | None = None
    limit: int = 100
    offset: int = 0


def _orm_to_record(model: GeoFeature) -> FeatureRecord:
    shapely_geom = to_shape(model.geom)
    return FeatureRecord(
        id=model.id,
        owner_id=model.owner_id,
        name=model.name,
        description=model.description,
        category=model.category,
        visibility=model.visibility,
        geom_type=model.geom_type,
        geometry=shapely_to_geojson_dict(shapely_geom),
        properties=dict(model.properties or {}),
        es_indexed_at=model.es_indexed_at,
        created_at=model.created_at,
        updated_at=model.updated_at,
    )


class FeatureRepositoryProtocol(Protocol):
    async def get_by_id(self, feature_id: uuid.UUID) -> FeatureRecord | None: ...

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
    ) -> FeatureRecord: ...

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
    ) -> FeatureRecord | None: ...

    async def delete(self, feature_id: uuid.UUID) -> bool: ...

    async def query(
        self,
        *,
        viewer_user_id: uuid.UUID | None,
        spatial_filter: FeatureSpatialFilter,
    ) -> tuple[list[FeatureRecord], int]: ...

    async def mark_es_indexed(self, feature_ids: list[uuid.UUID], indexed_at: datetime) -> None: ...

    def iter_all_batches(self, batch_size: int = 250) -> AsyncIterator[list[FeatureRecord]]: ...


class SqlAlchemyFeatureRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_by_id(self, feature_id: uuid.UUID) -> FeatureRecord | None:
        res = await self._session.execute(select(GeoFeature).where(GeoFeature.id == feature_id))
        row = res.scalar_one_or_none()
        return _orm_to_record(row) if row is not None else None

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
        shapely_geom = shape(geometry)
        entity = GeoFeature(
            id=uuid.uuid4(),
            owner_id=owner_id,
            name=name,
            description=description,
            category=category,
            visibility=visibility,
            geom_type=str(geometry["type"]),
            geom=from_shape(shapely_geom, srid=4326),
            properties=properties,
            es_indexed_at=None,
            created_at=now,
            updated_at=now,
        )
        self._session.add(entity)
        await self._session.commit()
        await self._session.refresh(entity)
        return _orm_to_record(entity)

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
        res = await self._session.execute(select(GeoFeature).where(GeoFeature.id == feature_id))
        entity = res.scalar_one_or_none()
        if entity is None:
            return None

        if name is not None:
            entity.name = name
        if description is not None:
            entity.description = description
        if category is not None:
            entity.category = category
        if visibility is not None:
            entity.visibility = visibility
        if geometry is not None:
            shapely_geom = shape(geometry)
            entity.geom_type = str(geometry["type"])
            entity.geom = from_shape(shapely_geom, srid=4326)
        if properties is not None:
            entity.properties = properties

        entity.es_indexed_at = None
        entity.updated_at = datetime.now(UTC)
        await self._session.commit()
        await self._session.refresh(entity)
        return _orm_to_record(entity)

    async def delete(self, feature_id: uuid.UUID) -> bool:
        res = await self._session.execute(select(GeoFeature).where(GeoFeature.id == feature_id))
        entity = res.scalar_one_or_none()
        if entity is None:
            return False
        await self._session.delete(entity)
        await self._session.commit()
        return True

    async def query(
        self,
        *,
        viewer_user_id: uuid.UUID | None,
        spatial_filter: FeatureSpatialFilter,
    ) -> tuple[list[FeatureRecord], int]:
        conditions = []
        if viewer_user_id is None:
            conditions.append(GeoFeature.visibility == "public")
        else:
            if spatial_filter.visibility == "private":
                conditions.append(GeoFeature.visibility == "private")
                conditions.append(GeoFeature.owner_id == viewer_user_id)
            elif spatial_filter.visibility == "public":
                conditions.append(GeoFeature.visibility == "public")
            else:
                conditions.append(
                    or_(
                        GeoFeature.visibility == "public",
                        GeoFeature.owner_id == viewer_user_id,
                    )
                )

        if spatial_filter.category:
            conditions.append(GeoFeature.category == spatial_filter.category)
        if spatial_filter.geom_type:
            conditions.append(GeoFeature.geom_type == spatial_filter.geom_type)

        if spatial_filter.bbox is not None:
            b = spatial_filter.bbox
            envelope = func.ST_MakeEnvelope(b.min_lon, b.min_lat, b.max_lon, b.max_lat, 4326)
            conditions.append(func.ST_Intersects(GeoFeature.geom, envelope))

        if spatial_filter.near is not None and spatial_filter.radius_meters is not None:
            pt = func.ST_SetSRID(
                func.ST_MakePoint(spatial_filter.near.lon, spatial_filter.near.lat), 4326
            )
            conditions.append(
                func.ST_DWithin(
                    cast(GeoFeature.geom, Geography),
                    cast(pt, Geography),
                    spatial_filter.radius_meters,
                )
            )

        if spatial_filter.intersects_geometry is not None:
            target_geom = func.ST_SetSRID(
                func.ST_GeomFromGeoJSON(json.dumps(spatial_filter.intersects_geometry)),
                4326,
            )
            conditions.append(func.ST_Intersects(GeoFeature.geom, target_geom))

        count_stmt = select(func.count()).select_from(GeoFeature).where(*conditions)
        total_res = await self._session.execute(count_stmt)
        total = int(total_res.scalar_one())

        data_stmt = (
            select(GeoFeature)
            .where(*conditions)
            .order_by(GeoFeature.created_at.desc(), GeoFeature.id.asc())
            .limit(spatial_filter.limit)
            .offset(spatial_filter.offset)
        )
        rows = (await self._session.execute(data_stmt)).scalars().all()
        return [_orm_to_record(r) for r in rows], total

    async def mark_es_indexed(self, feature_ids: list[uuid.UUID], indexed_at: datetime) -> None:
        if not feature_ids:
            return
        stmt = (
            update(GeoFeature)
            .where(GeoFeature.id.in_(feature_ids))
            .values(es_indexed_at=indexed_at)
        )
        await self._session.execute(stmt)
        await self._session.commit()

    async def iter_all_batches(self, batch_size: int = 250) -> AsyncIterator[list[FeatureRecord]]:
        offset = 0
        while True:
            stmt = (
                select(GeoFeature)
                .order_by(GeoFeature.created_at.asc(), GeoFeature.id.asc())
                .limit(batch_size)
                .offset(offset)
            )
            rows = (await self._session.execute(stmt)).scalars().all()
            if not rows:
                break
            yield [_orm_to_record(r) for r in rows]
            if len(rows) < batch_size:
                break
            offset += batch_size
