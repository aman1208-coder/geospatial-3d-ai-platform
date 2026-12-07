"""REST API endpoints for 3DGS uploads, job lifecycle, polling fallback, and signed assets."""

import json
import uuid
from typing import Any

from fastapi import APIRouter, Depends, File, Form, Header, Query, Response, UploadFile, status

from app.api.v1.auth import get_cache_manager, get_current_user, get_optional_current_user
from app.clients.queue_client import JobQueuePublisherProtocol, job_queue_publisher
from app.clients.redis_client import CacheManager
from app.clients.s3_client import ObjectStorageAdapterProtocol, s3_storage_adapter
from app.core.exceptions import ValidationAppError
from app.core.rate_limiter import UploadRateLimiter
from app.db.models.reconstruction import TERMINAL_JOB_STATUSES
from app.db.models.user import User
from app.db.session import get_db_session
from app.repositories.job_repo import JobRepositoryProtocol, SqlAlchemyJobRepository
from app.schemas.jobs import (
    JobAssetDeliveryResponse,
    JobListResponse,
    JobResponse,
    JobStatusLiteral,
    JobVisibilityLiteral,
)
from app.services.job_service import ReconstructionJobService

router = APIRouter(prefix="/jobs", tags=["3dgs-jobs"])

# Module-level rate limiter fallback state shared across requests
_default_rate_limiter: UploadRateLimiter | None = None


def get_job_repo(session=Depends(get_db_session)) -> JobRepositoryProtocol:  # type: ignore[no-untyped-def]
    return SqlAlchemyJobRepository(session)


def get_storage_adapter() -> ObjectStorageAdapterProtocol:
    return s3_storage_adapter


def get_queue_publisher() -> JobQueuePublisherProtocol:
    return job_queue_publisher


def get_upload_rate_limiter(
    cache: CacheManager = Depends(get_cache_manager),
) -> UploadRateLimiter:
    global _default_rate_limiter
    if _default_rate_limiter is None or _default_rate_limiter._cache is not cache:
        _default_rate_limiter = UploadRateLimiter(cache=cache)
    return _default_rate_limiter


def get_job_service(
    repo: JobRepositoryProtocol = Depends(get_job_repo),
    storage: ObjectStorageAdapterProtocol = Depends(get_storage_adapter),
    queue: JobQueuePublisherProtocol = Depends(get_queue_publisher),
    rate_limiter: UploadRateLimiter = Depends(get_upload_rate_limiter),
) -> ReconstructionJobService:
    return ReconstructionJobService(
        repo=repo,
        storage=storage,
        queue=queue,
        rate_limiter=rate_limiter,
    )


@router.post("", response_model=JobResponse, status_code=status.HTTP_202_ACCEPTED)
async def create_reconstruction_job(
    response: Response,
    file: UploadFile = File(
        ..., description="ZIP archive of JPEG/PNG/WebP images (+ optional poses)"
    ),
    name: str = Form(..., min_length=1, max_length=200),
    visibility: JobVisibilityLiteral = Form(default="private"),
    feature_id: uuid.UUID | None = Form(default=None),
    params_json: str = Form(default="{}"),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key", max_length=128),
    actor: User = Depends(get_current_user),
    service: ReconstructionJobService = Depends(get_job_service),
) -> JobResponse:
    cleaned_name = name.strip()
    if not cleaned_name:
        raise ValidationAppError("Job name cannot be blank.")
    try:
        parsed_params: dict[str, Any] = json.loads(params_json) if params_json else {}
        if not isinstance(parsed_params, dict):
            raise ValueError("params_json must be a JSON object.")
    except ValueError as exc:
        raise ValidationAppError(f"Invalid params_json: {exc}") from exc

    response.headers["Cache-Control"] = "private, no-store"
    result = await service.submit_job(
        actor=actor,
        name=cleaned_name,
        visibility=visibility,
        feature_id=feature_id,
        params=parsed_params,
        upload=file,
        idempotency_key=idempotency_key,
    )
    if result.idempotent_replay:
        response.status_code = status.HTTP_200_OK
    return result


@router.get("", response_model=JobListResponse)
async def list_my_reconstruction_jobs(
    response: Response,
    status_filter: JobStatusLiteral | None = Query(default=None, alias="status"),
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0, le=5000),
    actor: User = Depends(get_current_user),
    service: ReconstructionJobService = Depends(get_job_service),
) -> JobListResponse:
    response.headers["Cache-Control"] = "private, no-store"
    return await service.list_my_jobs(
        actor=actor,
        status=status_filter,
        limit=limit,
        offset=offset,
    )


@router.get("/{job_id}", response_model=JobResponse)
async def poll_reconstruction_job(
    job_id: uuid.UUID,
    response: Response,
    viewer: User | None = Depends(get_optional_current_user),
    service: ReconstructionJobService = Depends(get_job_service),
) -> JobResponse:
    """Durable HTTP polling fallback endpoint when WebSocket streaming is unavailable."""
    job = await service.get_job(job_id, viewer)
    response.headers["Cache-Control"] = "private, no-store"
    if job.status not in TERMINAL_JOB_STATUSES:
        response.headers["X-Poll-Interval-Seconds"] = "3"
    return job


@router.post("/{job_id}/cancel", response_model=JobResponse)
async def cancel_reconstruction_job(
    job_id: uuid.UUID,
    response: Response,
    actor: User = Depends(get_current_user),
    service: ReconstructionJobService = Depends(get_job_service),
) -> JobResponse:
    response.headers["Cache-Control"] = "no-store"
    return await service.cancel_job(job_id, actor)


@router.get("/{job_id}/assets", response_model=JobAssetDeliveryResponse)
async def get_reconstruction_job_assets(
    job_id: uuid.UUID,
    response: Response,
    viewer: User | None = Depends(get_optional_current_user),
    service: ReconstructionJobService = Depends(get_job_service),
) -> JobAssetDeliveryResponse:
    assets_resp = await service.get_signed_assets(job_id, viewer)
    # Never cache signed URL responses for private jobs in shared caches
    response.headers["Cache-Control"] = (
        "public, max-age=60" if assets_resp.visibility == "public" else "private, no-store"
    )
    return assets_resp
