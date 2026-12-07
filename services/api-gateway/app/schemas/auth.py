"""Authentication and RBAC user schemas."""

import re
import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
RoleLiteral = Literal["viewer", "editor", "admin"]


def _normalize_email(value: str) -> str:
    cleaned = value.strip().lower()
    if len(cleaned) > 255 or not EMAIL_REGEX.match(cleaned):
        raise ValueError("Provide a valid email address.")
    return cleaned


class UserRegisterRequest(BaseModel):
    email: str
    password: str = Field(..., min_length=8, max_length=128)
    full_name: str = Field(..., min_length=1, max_length=120)

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        return _normalize_email(v)

    @field_validator("full_name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("full_name cannot be blank.")
        return stripped


class UserLoginRequest(BaseModel):
    email: str
    password: str = Field(..., min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        return _normalize_email(v)


class RefreshTokenRequest(BaseModel):
    refresh_token: str = Field(..., min_length=16)


class RoleUpdateRequest(BaseModel):
    role: RoleLiteral


class UserResponse(BaseModel):
    id: uuid.UUID
    email: str
    full_name: str
    role: RoleLiteral
    is_active: bool
    created_at: datetime


class TokenPairResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int
    user: UserResponse
