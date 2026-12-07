"""Routing engine request/response, Phase 4 predictive trace, and saved route schemas."""

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.schemas.common import CoordinatePoint, GeoJSONLineString

TravelProfile = Literal["driving", "walking", "cycling"]
RouteObjective = Literal["fastest", "shortest", "lowest_predicted_eta", "balanced_eta_risk"]
SMART_ROUTE_OBJECTIVES: tuple[str, ...] = ("lowest_predicted_eta", "balanced_eta_risk")


class RouteStep(BaseModel):
    instruction: str
    distance_meters: float = Field(..., ge=0.0)
    duration_seconds: float = Field(..., ge=0.0)


class SmartPredictionTrace(BaseModel):
    bundle_version: str
    is_synthetic_data: bool
    horizon_minutes: int
    risk_weight_applied: float
    mean_eta_multiplier: float
    mean_hazard_risk: float
    coverage_ratio: float
    matched_segments: list[str] = Field(default_factory=list)
    max_prediction_age_seconds: float = 0.0


class RouteComputeRequest(BaseModel):
    origin: CoordinatePoint
    destination: CoordinatePoint
    waypoints: list[CoordinatePoint] = Field(default_factory=list, max_length=15)
    profile: TravelProfile = "driving"
    objective: RouteObjective = "fastest"
    risk_weight: float | None = Field(default=None, ge=0.0, le=5.0)


class RouteComputeResponse(BaseModel):
    profile: TravelProfile
    objective: RouteObjective
    origin: CoordinatePoint
    destination: CoordinatePoint
    waypoints: list[CoordinatePoint]
    geometry: GeoJSONLineString
    distance_meters: float = Field(..., ge=0.0)
    duration_seconds: float = Field(..., ge=0.0)
    baseline_duration_seconds: float | None = None
    predicted_duration_seconds: float | None = None
    weighted_objective_cost: float | None = None
    fallback_used: bool = False
    fallback_reason: str | None = None
    prediction_trace: SmartPredictionTrace | None = None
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
