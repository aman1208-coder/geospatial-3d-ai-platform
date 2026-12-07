"""PostGIS geospatial feature ORM model (Point, LineString, Polygon in EPSG:4326)."""

import uuid
from datetime import UTC, datetime
from typing import Any

from geoalchemy2 import Geometry, WKBElement
from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, String, Text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class GeoFeature(Base):
    __tablename__ = "geo_features"
    __table_args__ = (
        CheckConstraint(
            "visibility IN ('public', 'private')",
            name="valid_feature_visibility",
        ),
        CheckConstraint(
            "geom_type IN ('Point', 'LineString', 'Polygon')",
            name="valid_feature_geom_type",
        ),
        Index("ix_geo_features_visibility_category", "visibility", "category"),
        Index("ix_geo_features_owner_visibility", "owner_id", "visibility"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    owner_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    category: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    visibility: Mapped[str] = mapped_column(
        String(20), nullable=False, default="public", index=True
    )
    geom_type: Mapped[str] = mapped_column(String(20), nullable=False)
    geom: Mapped[WKBElement] = mapped_column(
        Geometry(geometry_type="GEOMETRY", srid=4326, spatial_index=True),
        nullable=False,
    )
    properties: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    es_indexed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )
