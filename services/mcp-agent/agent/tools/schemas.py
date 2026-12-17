"""Strict Pydantic v2 schemas and metadata for the 8 allowlisted Phase 5 MCP tools."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ToolCategory = Literal["read_only", "write_confirmed"]


class SearchKnowledgeBaseInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=3, max_length=400)
    top_k: int = Field(default=4, ge=1, le=6)


class SearchGeospatialFeaturesInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str | None = Field(default=None, max_length=200)
    category: str | None = Field(default=None, max_length=80)
    bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)
    near_lon: float | None = Field(default=None, ge=-180.0, le=180.0)
    near_lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    radius_meters: float | None = Field(default=None, gt=0.0, le=100_000.0)
    limit: int = Field(default=10, ge=1, le=20)

    @model_validator(mode="after")
    def _validate_geo_pair(self) -> "SearchGeospatialFeaturesInput":
        if (self.near_lon is None) != (self.near_lat is None):
            raise ValueError("near_lon and near_lat must be supplied together.")
        if self.bbox is not None:
            min_lon, min_lat, max_lon, max_lat = self.bbox
            if not (-180.0 <= min_lon < max_lon <= 180.0) or not (
                -90.0 <= min_lat < max_lat <= 90.0
            ):
                raise ValueError("Invalid WGS84 bbox coordinates.")
        return self


class ComputeRoutePreviewInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    origin_lon: float = Field(..., ge=-180.0, le=180.0)
    origin_lat: float = Field(..., ge=-90.0, le=90.0)
    dest_lon: float = Field(..., ge=-180.0, le=180.0)
    dest_lat: float = Field(..., ge=-90.0, le=90.0)
    profile: Literal["driving", "walking", "cycling"] = "driving"
    objective: Literal["fastest", "shortest", "lowest_predicted_eta", "balanced_eta_risk"] = (
        "lowest_predicted_eta"
    )
    risk_weight: float | None = Field(default=None, ge=0.0, le=5.0)


class GetReconstructionJobStatusInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str | None = Field(
        default=None,
        pattern=r"^[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}$",
    )


class ListVisionModelsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CreatePointFeatureInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=120)
    category: str = Field(..., min_length=1, max_length=60)
    lon: float = Field(..., ge=-180.0, le=180.0)
    lat: float = Field(..., ge=-90.0, le=90.0)
    visibility: Literal["private", "public"] = "private"
    description: str | None = Field(default=None, max_length=500)
    confirmation_token: str | None = Field(default=None, max_length=128)


class SaveComputedRouteInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=120)
    origin_lon: float = Field(..., ge=-180.0, le=180.0)
    origin_lat: float = Field(..., ge=-90.0, le=90.0)
    dest_lon: float = Field(..., ge=-180.0, le=180.0)
    dest_lat: float = Field(..., ge=-90.0, le=90.0)
    profile: Literal["driving", "walking", "cycling"] = "driving"
    objective: Literal["fastest", "shortest", "lowest_predicted_eta", "balanced_eta_risk"] = (
        "lowest_predicted_eta"
    )
    confirmation_token: str | None = Field(default=None, max_length=128)


class CancelReconstructionJobInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(
        ...,
        pattern=r"^[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}$",
    )
    confirmation_token: str | None = Field(default=None, max_length=128)


TOOL_SCHEMAS: dict[str, type[BaseModel]] = {
    "search_knowledge_base": SearchKnowledgeBaseInput,
    "search_geospatial_features": SearchGeospatialFeaturesInput,
    "compute_route_preview": ComputeRoutePreviewInput,
    "get_reconstruction_job_status": GetReconstructionJobStatusInput,
    "list_vision_models": ListVisionModelsInput,
    "create_point_feature": CreatePointFeatureInput,
    "save_computed_route": SaveComputedRouteInput,
    "cancel_reconstruction_job": CancelReconstructionJobInput,
}

TOOL_CATALOG: list[dict[str, Any]] = [
    {
        "name": "search_knowledge_base",
        "category": "read_only",
        "confirmation_required": False,
        "auth_required": False,
        "description": "Search approved /docs/*.md & README.md with file+line provenance.",
    },
    {
        "name": "search_geospatial_features",
        "category": "read_only",
        "confirmation_required": False,
        "auth_required": False,
        "description": "Search PostGIS/ES features (gateway enforces public+owner RBAC).",
    },
    {
        "name": "compute_route_preview",
        "category": "read_only",
        "confirmation_required": False,
        "auth_required": False,
        "description": "Preview baseline or ML smart route without persisting to DB.",
    },
    {
        "name": "get_reconstruction_job_status",
        "category": "read_only",
        "confirmation_required": False,
        "auth_required": True,
        "description": "Inspect caller-owned 3DGS job progress and status.",
    },
    {
        "name": "list_vision_models",
        "category": "read_only",
        "confirmation_required": False,
        "auth_required": True,
        "description": "List active CV model IDs, licenses, and runtime metadata.",
    },
    {
        "name": "create_point_feature",
        "category": "write_confirmed",
        "confirmation_required": True,
        "auth_required": True,
        "description": "Create a WGS84 point feature (requires confirmation token & RBAC).",
    },
    {
        "name": "save_computed_route",
        "category": "write_confirmed",
        "confirmation_required": True,
        "auth_required": True,
        "description": "Compute and persist a route to caller's account (confirmation gated).",
    },
    {
        "name": "cancel_reconstruction_job",
        "category": "write_confirmed",
        "confirmation_required": True,
        "auth_required": True,
        "description": "Irreversibly cancel a queued/running 3DGS job (confirmation gated).",
    },
]

EXCLUDED_ENDPOINTS_POLICY: list[str] = [
    "/api/v1/auth/* (login, register, refresh, logout, ws-ticket)",
    "/api/v1/admin/* (reindex, user role promotion, DLQ retry)",
    "/api/v1/metrics, /api/v1/admin/jobs/metrics, /api/v1/vision/metrics, "
    "/api/v1/routing/ml-status",
    "DELETE /api/v1/features/* and DELETE /api/v1/routing/saved/*",
    "POST /api/v1/jobs (250 MiB ZIP archive upload & paid GPU triggers)",
]

# Maps GeoAdapt model tool names -> strict MCP-agent allowlist names
GEOADAPT_TOOL_ALIAS_MAP: dict[str, str] = {
    "query_platform_docs": "search_knowledge_base",
    "search_locations": "search_geospatial_features",
    "compute_smart_route": "compute_route_preview",
    "get_3dgs_job_status": "get_reconstruction_job_status",
    "list_vision_models": "list_vision_models",
    "create_geo_feature": "create_point_feature",
}
