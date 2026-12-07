"""Geospatial feature CRUD and spatial query schemas."""

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.schemas.common import GeoJSONGeometry

VisibilityLiteral = Literal["public", "private"]
GeomTypeLiteral = Literal["Point", "LineString", "Polygon"]


class FeatureCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)
    category: str = Field(..., min_length=1, max_length=80)
    visibility: VisibilityLiteral = "public"
    geometry: GeoJSONGeometry
    properties: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name", "category")
    @classmethod
    def strip_non_empty(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned


class FeatureUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)
    category: str | None = Field(default=None, min_length=1, max_length=80)
    visibility: VisibilityLiteral | None = None
    geometry: GeoJSONGeometry | None = None
    properties: dict[str, Any] | None = None


class SpatialIntersectsRequest(BaseModel):
    geometry: GeoJSONGeometry
    category: str | None = Field(default=None, max_length=80)
    limit: int = Field(default=100, ge=1, le=500)


class FeatureResponse(BaseModel):
    id: uuid.UUID
    owner_id: uuid.UUID
    name: str
    description: str | None
    category: str
    visibility: VisibilityLiteral
    geom_type: GeomTypeLiteral
    geometry: dict[str, Any]
    properties: dict[str, Any]
    created_at: datetime
    updated_at: datetime


class FeatureCollectionResponse(BaseModel):
    type: Literal["FeatureCollection"] = "FeatureCollection"
    total: int
    items: list[FeatureResponse]
    cached: bool = False
