"""Admin-only endpoints for RBAC role updates and PostGIS -> Elasticsearch re-indexing."""

import uuid

from fastapi import APIRouter, Depends, Response

from app.api.v1.auth import get_auth_service, require_roles
from app.api.v1.features import get_feature_repo
from app.api.v1.search import get_search_service
from app.db.models.user import User, UserRole
from app.repositories.feature_repo import FeatureRepositoryProtocol
from app.schemas.auth import RoleUpdateRequest, UserResponse
from app.schemas.search import ReindexSummaryResponse
from app.services.auth_service import AuthService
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
