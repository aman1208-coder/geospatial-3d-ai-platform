"""Unit and integration tests for JWT authentication, token rotation/revocation, and RBAC."""

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.core.security import hash_password
from app.db.models.user import UserRole
from tests.conftest import TestContext


def test_register_login_and_duplicate_email(ctx: TestContext) -> None:
    reg = ctx.client.post(
        "/api/v1/auth/register",
        json={
            "email": "Alice@Example.com",
            "password": "StrongPassword123!",
            "full_name": "Alice Mapper",
        },
    )
    assert reg.status_code == 201
    data = reg.json()
    assert data["user"]["email"] == "alice@example.com"
    assert data["user"]["role"] == "viewer"
    assert reg.headers["Cache-Control"] == "no-store"
    assert "X-Request-ID" in reg.headers

    dup = ctx.client.post(
        "/api/v1/auth/register",
        json={
            "email": "alice@example.com",
            "password": "StrongPassword123!",
            "full_name": "Alice Duplicate",
        },
    )
    assert dup.status_code == 409

    bad_login = ctx.client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "WrongPassword!"},
    )
    assert bad_login.status_code == 401

    good_login = ctx.client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "StrongPassword123!"},
    )
    assert good_login.status_code == 200
    assert good_login.json()["access_token"]


def test_refresh_token_cannot_be_used_as_access_token_and_rotates_once(ctx: TestContext) -> None:
    reg = ctx.client.post(
        "/api/v1/auth/register",
        json={
            "email": "bob@example.com",
            "password": "StrongPassword123!",
            "full_name": "Bob Navigator",
        },
    ).json()

    refresh_tok = reg["refresh_token"]
    # Misusing refresh token as Bearer access token MUST fail
    misuse = ctx.client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {refresh_tok}"},
    )
    assert misuse.status_code == 401

    # Rotating refresh token works once
    rotated = ctx.client.post("/api/v1/auth/refresh", json={"refresh_token": refresh_tok})
    assert rotated.status_code == 200
    new_pair = rotated.json()

    # Replaying consumed refresh token MUST fail
    replay = ctx.client.post("/api/v1/auth/refresh", json={"refresh_token": refresh_tok})
    assert replay.status_code == 401

    # Logout revokes active access token immediately
    logout_resp = ctx.client.post(
        "/api/v1/auth/logout",
        headers={"Authorization": f"Bearer {new_pair['access_token']}"},
        json={"refresh_token": new_pair["refresh_token"]},
    )
    assert logout_resp.status_code == 204

    after_logout = ctx.client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {new_pair['access_token']}"},
    )
    assert after_logout.status_code == 401


@pytest.mark.asyncio()
async def test_rbac_role_enforcement_viewer_editor_admin(ctx: TestContext) -> None:
    # Seed an admin user directly in repository
    admin_user = await ctx.user_repo.create(
        email="admin@example.com",
        hashed_password=hash_password("AdminSecret123!"),
        full_name="Platform Admin",
        role=UserRole.ADMIN.value,
    )
    admin_login = ctx.client.post(
        "/api/v1/auth/login",
        json={"email": admin_user.email, "password": "AdminSecret123!"},
    ).json()
    admin_headers = {"Authorization": f"Bearer {admin_login['access_token']}"}

    # Register standard viewer
    viewer_reg = ctx.client.post(
        "/api/v1/auth/register",
        json={
            "email": "viewer@example.com",
            "password": "ViewerSecret123!",
            "full_name": "Standard Viewer",
        },
    ).json()
    viewer_id = viewer_reg["user"]["id"]
    viewer_headers = {"Authorization": f"Bearer {viewer_reg['access_token']}"}

    # Viewer cannot create PUBLIC feature (403)
    pub_attempt = ctx.client.post(
        "/api/v1/features",
        headers=viewer_headers,
        json={
            "name": "Unauthorized Public Landmark",
            "category": "landmark",
            "visibility": "public",
            "geometry": {"type": "Point", "coordinates": [77.5946, 12.9716]},
        },
    )
    assert pub_attempt.status_code == 403

    # Viewer cannot call admin role endpoint (403)
    admin_attempt = ctx.client.patch(
        f"/api/v1/admin/users/{viewer_id}/role",
        headers=viewer_headers,
        json={"role": "admin"},
    )
    assert admin_attempt.status_code == 403

    # Admin promotes viewer -> editor
    promote = ctx.client.patch(
        f"/api/v1/admin/users/{viewer_id}/role",
        headers=admin_headers,
        json={"role": "editor"},
    )
    assert promote.status_code == 200
    assert promote.json()["role"] == "editor"

    # Promoted editor CAN now publish public geospatial features
    pub_ok = ctx.client.post(
        "/api/v1/features",
        headers=viewer_headers,
        json={
            "name": "Authorized Public Hub",
            "category": "transit",
            "visibility": "public",
            "geometry": {"type": "Point", "coordinates": [77.5946, 12.9716]},
        },
    )
    assert pub_ok.status_code == 201


def test_production_settings_rejects_placeholder_secrets_and_mock_routing() -> None:
    with pytest.raises(ValidationError):
        Settings(
            environment="production",
            jwt_secret_key="replace_with_256bit_hex_secret_in_local_env_0000000000000000",
            jwt_refresh_secret_key="a" * 48,
            routing_allow_dev_mock=False,
        )

    with pytest.raises(ValidationError):
        Settings(
            environment="production",
            jwt_secret_key="a" * 48,
            jwt_refresh_secret_key="b" * 48,
            routing_allow_dev_mock=True,
        )
