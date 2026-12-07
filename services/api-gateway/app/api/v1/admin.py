"""Admin-only endpoints for RBAC, PostGIS -> ES re-indexing, and 3DGS Dead-Letter Queue review."""

import uuid

from fastapi import APIRouter, Depends, Query, Response

from app.api.v1.auth import get_auth_service, require_roles
from app.api.v1.features import get_feature_repo
from app.api.v1.jobs import get_job_service
from app.api.v1.search import get_search_service
from app.db.models.user import User, UserRole
from app.repositories.feature_repo import FeatureRepositoryProtocol
from app.schemas.auth import RoleUpdateRequest, UserResponse
from app.schemas.jobs import DeadLetterItemResponse, DeadLetterRetryRequest, JobResponse
from app.schemas.search import ReindexSummaryResponse
from app.services.auth_service import AuthService
from app.services.job_service import ReconstructionJobService
from app.services.search_service import SearchService

router = APIRouter(prefix="/admin", tags=["admin"])
require_admin = require_roles(UserRole.ADMIN.value)


@router.post("/search/reindex", response_model=ReindexSummaryResponse)
async def trigger_postgis_to_es_reindex(
    response: Response,
    _admin: User = Depends(require_admin),
    feature_repo: FeatureRepositoryProtocol = Depends(get_feature_repo),
    search_service: SearchService = Depends(get_search_service),
) -> ReindexSummaryResponse:
    response.headers["Cache-Control"] = "no-store"
    return await search_service.reindex_all(feature_repo)


@router.patch("/users/{user_id}/role", response_model=UserResponse)
async def change_user_role(
    user_id: uuid.UUID,
    payload: RoleUpdateRequest,
    response: Response,
    _admin: User = Depends(require_admin),
    auth_service: AuthService = Depends(get_auth_service),
) -> UserResponse:
    response.headers["Cache-Control"] = "no-store"
    return await auth_service.update_user_role(user_id, payload.role)


@router.get("/jobs/dlq", response_model=list[DeadLetterItemResponse])
async def list_dead_letter_jobs(
    response: Response,
    unreviewed_only: bool = Query(default=False),
    _admin: User = Depends(require_admin),
    job_service: ReconstructionJobService = Depends(get_job_service),
) -> list[DeadLetterItemResponse]:
    response.headers["Cache-Control"] = "no-store"
    return await job_service.list_dlq(unreviewed_only=unreviewed_only)


@router.post("/jobs/{job_id}/retry", response_model=JobResponse)
async def retry_dead_letter_job(
    job_id: uuid.UUID,
    payload: DeadLetterRetryRequest,
    response: Response,
    admin: User = Depends(require_admin),
    job_service: ReconstructionJobService = Depends(get_job_service),
) -> JobResponse:
    response.headers["Cache-Control"] = "no-store"
    return await job_service.admin_retry_dead_letter(
        job_id=job_id,
        admin=admin,
        resolution_notes=payload.resolution_notes,
    )
