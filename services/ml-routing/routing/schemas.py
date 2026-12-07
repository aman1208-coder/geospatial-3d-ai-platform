"""Strict Pydantic v2 contracts for Phase 4 prediction, smart scoring, jobs, and feedback."""

from typing import Any, Literal

from pydantic import BaseModel, Field

SmartObjectiveLiteral = Literal["lowest_predicted_eta", "balanced_eta_risk"]


class SegmentObservationItem(BaseModel):
    segment_id: str = Field(..., min_length=1, max_length=64)
    timestamp_utc: str
    speed_kph: float = Field(..., ge=0.5, le=180.0)
    free_flow_speed_kph: float = Field(..., ge=10.0, le=150.0)
    length_meters: float = Field(..., ge=5.0, le=100_000.0)
    volume_veh_per_5m: float = Field(..., ge=0.0, le=5000.0)
    occupancy_pct: float = Field(..., ge=0.0, le=100.0)
    road_class: Literal["motorway", "arterial", "collector", "local"] = "arterial"
    lanes: int = Field(default=2, ge=1, le=12)
    cv_vehicle_count: float | None = Field(default=None, ge=0.0)
    cv_obstacle_area_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    cv_water_area_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    cv_visibility_score: float | None = Field(default=None, ge=0.0, le=1.0)


class OnlinePredictRequest(BaseModel):
    observations: list[SegmentObservationItem] = Field(..., min_length=12, max_length=2000)


class SegmentForecastItem(BaseModel):
    prediction_id: str
    segment_id: str
    predicted_speed_kph: float
    predicted_eta_multiplier: float
    predicted_hazard_risk: float
    free_flow_speed_kph: float
    length_meters: float
    observed_at_utc: str
    predicted_for_utc: str
    expires_at_utc: str
    bundle_version: str
    is_synthetic_data: bool
    is_stale: bool = False
    age_seconds: float = 0.0


class OnlinePredictResponse(BaseModel):
    bundle_version: str
    is_synthetic_data: bool
    horizon_minutes: int
    count: int
    predictions: list[SegmentForecastItem]
    warning: str | None = None


class CandidateLineGeometry(BaseModel):
    type: Literal["LineString"] = "LineString"
    coordinates: list[list[float]] = Field(..., min_length=2)


class CandidateRouteInput(BaseModel):
    candidate_id: str = Field(..., min_length=1, max_length=64)
    geometry: CandidateLineGeometry
    distance_meters: float = Field(..., ge=0.0)
    base_duration_seconds: float = Field(..., gt=0.0)
    segment_ids: list[str] | None = None


class SmartRouteScoreRequest(BaseModel):
    objective: SmartObjectiveLiteral
    candidates: list[CandidateRouteInput] = Field(..., min_length=1, max_length=10)
    risk_weight: float | None = Field(default=None, ge=0.0, le=5.0)


class ScoredCandidateRoute(BaseModel):
    candidate_id: str
    base_duration_seconds: float
    predicted_duration_seconds: float
    weighted_objective_cost: float
    mean_eta_multiplier: float
    mean_hazard_risk: float
    matched_segments: list[str]
    coverage_ratio: float = Field(..., ge=0.0, le=1.0)


class SmartRouteScoreResponse(BaseModel):
    objective: SmartObjectiveLiteral
    risk_weight_applied: float
    fallback_recommended: bool
    fallback_reason: str | None = None
    selected_candidate_id: str | None = None
    bundle_version: str | None = None
    is_synthetic_data: bool = False
    horizon_minutes: int = 15
    max_prediction_age_seconds: float = 0.0
    scored_candidates: list[ScoredCandidateRoute] = Field(default_factory=list)
    warning: str | None = None


class GroundTruthFeedbackRequest(BaseModel):
    prediction_id: str | None = None
    segment_id: str | None = None
    target_timestamp_utc: str | None = None
    actual_speed_kph: float | None = Field(default=None, ge=0.5, le=180.0)
    actual_eta_multiplier: float | None = Field(default=None, ge=0.2, le=15.0)


class JobTriggerRequest(BaseModel):
    job_type: Literal["batch_predict", "scheduled_train"]
    wait_for_completion: bool = False


class RegistryCatalogResponse(BaseModel):
    champion_version: str | None
    champion_manifest: dict[str, Any] | None
    versions: list[dict[str, Any]]
