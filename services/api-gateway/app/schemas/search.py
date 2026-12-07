"""Elasticsearch text + geospatial search and re-indexing schemas."""

import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas.common import BoundingBox, CoordinatePoint


class SearchHitItem(BaseModel):
    id: uuid.UUID
    owner_id: uuid.UUID
    name: str
    description: str | None = None
    category: str
    visibility: Literal["public", "private"]
    geom_type: Literal["Point", "LineString", "Polygon"]
    centroid: CoordinatePoint
    geometry: dict[str, Any]
    properties: dict[str, Any] = Field(default_factory=dict)
    score: float | None = None
    distance_meters: float | None = None


class SearchResponse(BaseModel):
    query: str | None
    total: int
    hits: list[SearchHitItem]
    cached: bool = False


class ReindexSummaryResponse(BaseModel):
    status: Literal["completed"]
    alias: str
    new_index: str
    indexed_count: int
    removed_indices: list[str]


class SearchQueryFilter(BaseModel):
    q: str | None = Field(default=None, max_length=200)
    category: str | None = Field(default=None, max_length=80)
    geom_type: Literal["Point", "LineString", "Polygon"] | None = None
    bbox: BoundingBox | None = None
    near: CoordinatePoint | None = None
    radius_meters: float | None = Field(default=None, gt=0.0, le=500_000.0)
    limit: int = Field(default=25, ge=1, le=100)
    offset: int = Field(default=0, ge=0, le=10_000)
