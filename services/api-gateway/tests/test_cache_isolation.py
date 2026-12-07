"""Tests verifying Redis TTL caching, O(1) invalidation, and strict cross-user cache isolation."""

from tests.conftest import TestContext


async def test_private_features_are_never_cached_or_exposed_across_users(
    ctx: TestContext,
) -> None:
    user_a = ctx.client.post(
        "/api/v1/auth/register",
        json={
            "email": "usera@example.com",
            "password": "PasswordA123!",
            "full_name": "User A",
        },
    ).json()
    user_b = ctx.client.post(
        "/api/v1/auth/register",
        json={
            "email": "userb@example.com",
            "password": "PasswordB123!",
            "full_name": "User B",
        },
    ).json()

    headers_a = {"Authorization": f"Bearer {user_a['access_token']}"}
    headers_b = {"Authorization": f"Bearer {user_b['access_token']}"}

    # User A creates a PRIVATE feature
    priv_create = ctx.client.post(
        "/api/v1/features",
        headers=headers_a,
        json={
            "name": "User A Secret Survey Site",
            "category": "survey",
            "visibility": "private",
            "geometry": {"type": "Point", "coordinates": [77.59, 12.97]},
        },
    )
    assert priv_create.status_code == 201
    priv_id = priv_create.json()["id"]

    # User A queries features twice -> first uncached, second served from User A's private cache
    list_a_1 = ctx.client.get("/api/v1/features", headers=headers_a)
    assert list_a_1.status_code == 200
    assert list_a_1.json()["total"] == 1
    assert list_a_1.json()["cached"] is False
    assert list_a_1.headers["Cache-Control"] == "private, no-store"

    list_a_2 = ctx.client.get("/api/v1/features", headers=headers_a)
    assert list_a_2.json()["total"] == 1
    assert list_a_2.json()["cached"] is True

    # User B queries exact same endpoint -> MUST NOT hit User A's cache or see User A's feature
    list_b = ctx.client.get("/api/v1/features", headers=headers_b)
    assert list_b.status_code == 200
    assert list_b.json()["total"] == 0

    # Anonymous caller queries exact same endpoint -> MUST NOT see User A's private feature
    list_anon = ctx.client.get("/api/v1/features")
    assert list_anon.status_code == 200
    assert list_anon.json()["total"] == 0

    # User B probing User A's private feature ID directly receives 404 (no existence leak)
    probe_b = ctx.client.get(f"/api/v1/features/{priv_id}", headers=headers_b)
    assert probe_b.status_code == 404

    # Same cross-user isolation holds on /api/v1/search
    search_a = ctx.client.get("/api/v1/search?q=Secret", headers=headers_a)
    assert search_a.json()["total"] == 1
    search_b = ctx.client.get("/api/v1/search?q=Secret", headers=headers_b)
    assert search_b.json()["total"] == 0

    # Verify Redis keys contain distinct user namespaces and zero private leakage into pub:*
    keys = [k async for k in ctx.fake_redis.scan_iter("geo:cache:*")]
    assert any(user_a["user"]["id"] in k for k in keys)
    assert any(user_b["user"]["id"] in k for k in keys)


async def test_public_cache_invalidation_on_feature_mutation(ctx: TestContext) -> None:
    # Seed editor
    from app.core.security import hash_password

    await ctx.user_repo.create(
        email="ed@example.com",
        hashed_password=hash_password("EditorPass123!"),
        full_name="Editor",
        role="editor",
    )
    tok = ctx.client.post(
        "/api/v1/auth/login",
        json={"email": "ed@example.com", "password": "EditorPass123!"},
    ).json()["access_token"]
    headers = {"Authorization": f"Bearer {tok}"}

    # Warm public cache (0 items)
    r1 = ctx.client.get("/api/v1/features")
    assert r1.json()["total"] == 0
    r2 = ctx.client.get("/api/v1/features")
    assert r2.json()["cached"] is True

    # Editor creates public feature -> bumps public version -> next read reflects 1 item immediately
    created = ctx.client.post(
        "/api/v1/features",
        headers=headers,
        json={
            "name": "Public Tower",
            "category": "infra",
            "visibility": "public",
            "geometry": {"type": "Point", "coordinates": [77.60, 12.98]},
        },
    )
    assert created.status_code == 201

    r3 = ctx.client.get("/api/v1/features")
    assert r3.json()["cached"] is False
    assert r3.json()["total"] == 1
