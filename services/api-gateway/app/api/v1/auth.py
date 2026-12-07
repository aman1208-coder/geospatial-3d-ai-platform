"""Authentication endpoints: register, login, refresh, logout, and current-user profile."""

from fastapi import APIRouter, Depends, Response, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.clients.redis_client import CacheManager, cache_manager
from app.config import settings
from app.core.exceptions import AuthenticationError
from app.db.models.user import User
from app.db.session import get_db_session
from app.repositories.user_repo import SqlAlchemyUserRepository, UserRepositoryProtocol
from app.schemas.auth import (
    RefreshTokenRequest,
    TokenPairResponse,
    UserLoginRequest,
    UserRegisterRequest,
    UserResponse,
)
from app.schemas.jobs import WsTicketResponse
from app.services.auth_service import AuthService, user_to_response

router = APIRouter(prefix="/auth", tags=["auth"])
bearer_scheme = HTTPBearer(auto_error=False)


def get_cache_manager() -> CacheManager:
    return cache_manager


def get_user_repo(session=Depends(get_db_session)) -> UserRepositoryProtocol:  # type: ignore[no-untyped-def]
    return SqlAlchemyUserRepository(session)


def get_auth_service(
    user_repo: UserRepositoryProtocol = Depends(get_user_repo),
    cache: CacheManager = Depends(get_cache_manager),
) -> AuthService:
    return AuthService(user_repo=user_repo, cache=cache)


async def get_optional_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    auth_service: AuthService = Depends(get_auth_service),
) -> User | None:
    if credentials is None:
        return None
    if credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise AuthenticationError("Invalid Authorization scheme; expected Bearer token.")
    return await auth_service.resolve_access_user(credentials.credentials)


async def get_current_user(
    user: User | None = Depends(get_optional_current_user),
) -> User:
    if user is None:
        raise AuthenticationError("Authentication required.")
    return user


def require_roles(*allowed_roles: str):  # type: ignore[no-untyped-def]
    async def _guard(user: User = Depends(get_current_user)) -> User:
        if user.role not in allowed_roles:
            from app.core.exceptions import AuthorizationError

            raise AuthorizationError(
                f"Role '{user.role}' is not authorized; "
                f"requires one of: {', '.join(allowed_roles)}."
            )
        return user

    return _guard


@router.post("/register", response_model=TokenPairResponse, status_code=status.HTTP_201_CREATED)
async def register_user(
    payload: UserRegisterRequest,
    response: Response,
    auth_service: AuthService = Depends(get_auth_service),
) -> TokenPairResponse:
    response.headers["Cache-Control"] = "no-store"
    return await auth_service.register(payload)


@router.post("/login", response_model=TokenPairResponse)
async def login_user(
    payload: UserLoginRequest,
    response: Response,
    auth_service: AuthService = Depends(get_auth_service),
) -> TokenPairResponse:
    response.headers["Cache-Control"] = "no-store"
    return await auth_service.login(payload)


@router.post("/refresh", response_model=TokenPairResponse)
async def refresh_tokens(
    payload: RefreshTokenRequest,
    response: Response,
    auth_service: AuthService = Depends(get_auth_service),
) -> TokenPairResponse:
    response.headers["Cache-Control"] = "no-store"
    return await auth_service.refresh(payload.refresh_token)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout_user(
    payload: RefreshTokenRequest | None = None,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    auth_service: AuthService = Depends(get_auth_service),
) -> Response:
    if credentials is None or not credentials.credentials:
        raise AuthenticationError("Authentication required.")
    await auth_service.logout(
        access_token=credentials.credentials,
        refresh_token=payload.refresh_token if payload else None,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/me", response_model=UserResponse)
async def get_me(
    response: Response,
    current_user: User = Depends(get_current_user),
) -> UserResponse:
    response.headers["Cache-Control"] = "private, no-store"
    return user_to_response(current_user)


@router.post("/ws-ticket", response_model=WsTicketResponse)
async def create_websocket_ticket(
    response: Response,
    current_user: User = Depends(get_current_user),
    cache: CacheManager = Depends(get_cache_manager),
) -> WsTicketResponse:
    """Issues a short-lived single-use opaque ticket for browser WebSocket connections."""
    response.headers["Cache-Control"] = "private, no-store"
    ttl = settings.ws_ticket_ttl_seconds
    ticket = await cache.issue_ws_ticket(current_user.id, ttl_seconds=ttl)
    return WsTicketResponse(ticket=ticket, expires_in_seconds=ttl)
