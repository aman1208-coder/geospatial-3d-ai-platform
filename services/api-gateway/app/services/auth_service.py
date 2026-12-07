"""Authentication, token rotation/revocation, and RBAC user management service."""

import time
import uuid

from app.clients.redis_client import CacheManager
from app.core.exceptions import AuthenticationError, ConflictError, NotFoundError
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_access_token,
    decode_refresh_token,
    hash_password,
    verify_password,
)
from app.db.models.user import User, UserRole
from app.repositories.user_repo import UserRepositoryProtocol
from app.schemas.auth import TokenPairResponse, UserLoginRequest, UserRegisterRequest, UserResponse


def user_to_response(user: User) -> UserResponse:
    return UserResponse(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        role=user.role,  # type: ignore[arg-type]
        is_active=user.is_active,
        created_at=user.created_at,
    )


class AuthService:
    def __init__(self, user_repo: UserRepositoryProtocol, cache: CacheManager) -> None:
        self._users = user_repo
        self._cache = cache

    async def register(self, payload: UserRegisterRequest) -> TokenPairResponse:
        existing = await self._users.get_by_email(payload.email)
        if existing is not None:
            raise ConflictError("An account with this email address already exists.")

        user = await self._users.create(
            email=payload.email,
            hashed_password=hash_password(payload.password),
            full_name=payload.full_name,
            role=UserRole.VIEWER.value,
        )
        return self._issue_tokens(user)

    async def login(self, payload: UserLoginRequest) -> TokenPairResponse:
        user = await self._users.get_by_email(payload.email)
        if user is None or not verify_password(payload.password, user.hashed_password):
            raise AuthenticationError("Invalid email or password.")
        if not user.is_active:
            raise AuthenticationError("User account is disabled.")
        return self._issue_tokens(user)

    async def refresh(self, refresh_token: str) -> TokenPairResponse:
        decoded = decode_refresh_token(refresh_token)
        if await self._cache.is_token_jti_revoked(decoded.jti):
            raise AuthenticationError("Refresh token has already been rotated or revoked.")

        remaining_ttl = max(1, decoded.exp - int(time.time()))
        await self._cache.revoke_token_jti(decoded.jti, remaining_ttl)

        user = await self._users.get_by_id(decoded.user_id)
        if user is None or not user.is_active:
            raise AuthenticationError("Account associated with token is inactive or missing.")

        return self._issue_tokens(user)

    async def logout(self, access_token: str, refresh_token: str | None = None) -> None:
        decoded_access = decode_access_token(access_token)
        rem_access = max(1, decoded_access.exp - int(time.time()))
        await self._cache.revoke_token_jti(decoded_access.jti, rem_access)

        if refresh_token:
            try:
                decoded_refresh = decode_refresh_token(refresh_token)
                rem_refresh = max(1, decoded_refresh.exp - int(time.time()))
                await self._cache.revoke_token_jti(decoded_refresh.jti, rem_refresh)
            except AuthenticationError:
                pass

    async def resolve_access_user(self, token: str) -> User:
        decoded = decode_access_token(token)
        if await self._cache.is_token_jti_revoked(decoded.jti):
            raise AuthenticationError("Access token has been revoked.")

        user = await self._users.get_by_id(decoded.user_id)
        if user is None or not user.is_active:
            raise AuthenticationError("Authenticated user is inactive or no longer exists.")
        return user

    async def update_user_role(self, target_user_id: uuid.UUID, new_role: str) -> UserResponse:
        updated = await self._users.update_role(target_user_id, new_role)
        if updated is None:
            raise NotFoundError(f"User '{target_user_id}' was not found.")
        return user_to_response(updated)

    def _issue_tokens(self, user: User) -> TokenPairResponse:
        access_token, _, expires_in = create_access_token(user.id, user.role)
        refresh_token, _, _ = create_refresh_token(user.id)
        return TokenPairResponse(
            access_token=access_token,
            refresh_token=refresh_token,
            expires_in=expires_in,
            user=user_to_response(user),
        )
