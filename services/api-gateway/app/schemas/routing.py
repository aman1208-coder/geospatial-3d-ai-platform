"""Routing engine request/response and saved route schemas."""

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.schemas.common import CoordinatePoint, GeoJSONLineString

TravelProfile = Literal["driving", "walking", "cycling"]
RouteObjective = Literal["fastest", "shortest"]


class RouteStep(BaseModel):
    instruction: str
    distance_meters: float = Field(..., ge=0.0)
    duration_seconds: float = Field(..., ge=0.0)


class RouteComputeRequest(BaseModel):
    origin: CoordinatePoint
    destination: CoordinatePoint
    waypoints: list[CoordinatePoint] = Field(default_factory=list, max_length=15)
    profile: TravelProfile = "driving"
    objective: RouteObjective = "fastest"


class RouteComputeResponse(BaseModel):
    profile: TravelProfile
    objective: RouteObjective
    origin: CoordinatePoint
    destination: CoordinatePoint
    waypoints: list[CoordinatePoint]
    geometry: GeoJSONLineString
    distance_meters: float = Field(..., ge=0.0)
    duration_seconds: float = Field(..., ge=0.0)
    steps: list[RouteStep] = Field(default_factory=list)
    provider: str
    is_mock: bool = False
    warning: str | None = None
    cached: bool = False


class SavedRouteCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    route_request: RouteComputeRequest

    @field_validator("name")
    @classmethod
    def check_name(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Route name cannot be blank.")
        return stripped


class SavedRouteResponse(BaseModel):
    id: uuid.UUID
    user_id: uuid.UUID
    name: str
    profile: TravelProfile
    objective: RouteObjective
    origin: CoordinatePoint
    destination: CoordinatePoint
    waypoints: list[CoordinatePoint]
    geometry: dict[str, object]
    distance_meters: float
    duration_seconds: float
    provider: str
    is_mock: bool
    created_at: datetime
