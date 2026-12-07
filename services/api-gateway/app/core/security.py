"""Password hashing and JWT access/refresh token utilities."""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from jose import JWTError, jwt
from passlib.context import CryptContext

from app.config import settings
from app.core.exceptions import AuthenticationError

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


@dataclass(frozen=True)
class DecodedToken:
    user_id: uuid.UUID
    jti: str
    token_type: str
    exp: int
    role: str | None = None


def hash_password(plain_password: str) -> str:
    return pwd_context.hash(plain_password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password, hashed_password)


def create_access_token(user_id: uuid.UUID, role: str) -> tuple[str, str, int]:
    now = datetime.now(UTC)
    expires_delta = timedelta(minutes=settings.jwt_access_token_expire_minutes)
    exp_dt = now + expires_delta
    jti = str(uuid.uuid4())
    payload = {
        "sub": str(user_id),
        "role": role,
        "typ": "access",
        "jti": jti,
        "iat": int(now.timestamp()),
        "exp": int(exp_dt.timestamp()),
    }
    encoded = jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)
    return encoded, jti, int(expires_delta.total_seconds())


def create_refresh_token(user_id: uuid.UUID) -> tuple[str, str, int]:
    now = datetime.now(UTC)
    expires_delta = timedelta(days=settings.jwt_refresh_token_expire_days)
    exp_dt = now + expires_delta
    jti = str(uuid.uuid4())
    payload = {
        "sub": str(user_id),
        "typ": "refresh",
        "jti": jti,
        "iat": int(now.timestamp()),
        "exp": int(exp_dt.timestamp()),
    }
    encoded = jwt.encode(payload, settings.jwt_refresh_secret_key, algorithm=settings.jwt_algorithm)
    return encoded, jti, int(expires_delta.total_seconds())


def _decode_token(token: str, *, secret: str, expected_type: str) -> DecodedToken:
    try:
        payload = jwt.decode(token, secret, algorithms=[settings.jwt_algorithm])
    except JWTError as exc:
        raise AuthenticationError("Token signature or expiration is invalid.") from exc

    token_type = payload.get("typ")
    sub = payload.get("sub")
    jti = payload.get("jti")
    exp = payload.get("exp")
    if token_type != expected_type or not sub or not jti or not isinstance(exp, int):
        raise AuthenticationError("Token claims are malformed or wrong token type.")

    try:
        parsed_uid = uuid.UUID(str(sub))
    except ValueError as exc:
        raise AuthenticationError("Token subject is invalid.") from exc

    role = payload.get("role")
    return DecodedToken(
        user_id=parsed_uid,
        jti=str(jti),
        token_type=str(token_type),
        exp=exp,
        role=str(role) if role is not None else None,
    )


def decode_access_token(token: str) -> DecodedToken:
    return _decode_token(token, secret=settings.jwt_secret_key, expected_type="access")


def decode_refresh_token(token: str) -> DecodedToken:
    return _decode_token(token, secret=settings.jwt_refresh_secret_key, expected_type="refresh")
