"""Pydantic v2 request/response contracts for Phase 2 3DGS jobs, assets, WS, DLQ, and metrics."""

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

JobStatusLiteral = Literal["queued", "running", "succeeded", "failed", "cancelled"]
JobVisibilityLiteral = Literal["private", "public"]
ArtifactTypeLiteral = Literal["ply", "splat", "cameras_json", "preview"]


class ArtifactMetadataResponse(BaseModel):
    id: uuid.UUID
    artifact_type: ArtifactTypeLiteral
    content_type: str
    size_bytes: int
    sha256: str
    gaussian_count: int | None = None
    pipeline_engine: str
    pipeline_version: str
    is_mock: bool
    created_at: datetime


class ArtifactSignedDownloadItem(ArtifactMetadataResponse):
    download_url: str
    expires_in_seconds: int | None
    cache_control: str
    delivery_mode: str


class JobResponse(BaseModel):
    id: uuid.UUID
    owner_id: uuid.UUID
    feature_id: uuid.UUID | None = None
    name: str
    visibility: JobVisibilityLiteral
    status: JobStatusLiteral
    stage: str
    progress_percent: int = Field(..., ge=0, le=100)
    input_format: str
    image_count: int
    has_colmap_poses: bool
    source_size_bytes: int
    pipeline_engine: str
    pipeline_version: str
    is_mock: bool
    attempt_count: int
    max_retries: int
    timeout_seconds: int
    cancel_requested: bool
    error_code: str | None = None
    error_message: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    artifacts: list[ArtifactMetadataResponse] = Field(default_factory=list)
    idempotent_replay: bool = False
    warning: str | None = None
    queued_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    updated_at: datetime


class JobListResponse(BaseModel):
    total: int
    items: list[JobResponse]


class JobAssetDeliveryResponse(BaseModel):
    job_id: uuid.UUID
    visibility: JobVisibilityLiteral
    pipeline_engine: str
    pipeline_version: str
    is_mock: bool
    warning: str | None = None
    assets: list[ArtifactSignedDownloadItem]


class DeadLetterItemResponse(BaseModel):
    id: uuid.UUID
    job_id: uuid.UUID
    owner_id: uuid.UUID
    attempt_count: int
    error_code: str
    error_message: str
    payload_snapshot: dict[str, Any]
    failed_at: datetime
    reviewed_at: datetime | None = None
    reviewed_by: uuid.UUID | None = None
    resolution_notes: str | None = None


class DeadLetterRetryRequest(BaseModel):
    resolution_notes: str = Field(
        default="Re-queued by admin after failure review.", max_length=500
    )


class WsTicketResponse(BaseModel):
    ticket: str
    expires_in_seconds: int


class JobProgressWsEvent(BaseModel):
    event: Literal["snapshot", "progress", "terminal"]
    job_id: uuid.UUID
    status: JobStatusLiteral
    stage: str
    progress_percent: int
    attempt_count: int
    pipeline_engine: str
    pipeline_version: str
    is_mock: bool
    error_code: str | None = None
    error_message: str | None = None
    updated_at: datetime


class DurationStats(BaseModel):
    completed_jobs: int
    avg_seconds: float
    p95_seconds: float
    max_seconds: float


class ReconstructionMetricsResponse(BaseModel):
    queue_depth: int
    jobs_by_status: dict[str, int]
    dlq_unreviewed_count: int
    duration_seconds: DurationStats
    workers_gpu: list[dict[str, Any]]
