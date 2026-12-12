"""Phase 5: additive /api/v1/agent proxy forwards the caller's JWT and adds no privileges."""

import httpx

from app.api.v1.agent import get_agent_http_client
from tests.conftest import TestContext


def _register(ctx: TestContext) -> dict[str, str]:
    reg = ctx.client.post(
        "/api/v1/auth/register",
        json={"email": "agent@example.com", "password": "StrongPassword123!", "full_name": "A"},
    ).json()
    return {"Authorization": f"Bearer {reg['access_token']}"}


def _install_fake_agent(ctx: TestContext, seen: list[httpx.Request]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/v1/tools":
            return httpx.Response(200, json={"tools": []})
        return httpx.Response(200, json={"echo": request.url.path})

    async def _client():  # type: ignore[no-untyped-def]
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://agent.test"
        ) as c:
            yield c

    ctx.app.dependency_overrides[get_agent_http_client] = _client


def test_agent_routes_require_authentication(ctx: TestContext) -> None:
    seen: list[httpx.Request] = []
    _install_fake_agent(ctx, seen)
    assert ctx.client.get("/api/v1/agent/tools").status_code == 401
    assert ctx.client.post("/api/v1/agent/chat", json={"message": "hi"}).status_code == 401
    assert seen == []


def test_proxy_forwards_callers_own_bearer_token(ctx: TestContext) -> None:
    seen: list[httpx.Request] = []
    _install_fake_agent(ctx, seen)
    hdrs = _register(ctx)
    r = ctx.client.post("/api/v1/agent/chat", json={"message": "hello"}, headers=hdrs)
    assert r.status_code == 200 and r.json() == {"echo": "/v1/chat"}
    assert r.headers["cache-control"] == "private, no-store"
    assert seen[-1].headers["authorization"] == hdrs["Authorization"]
    assert ctx.client.get("/api/v1/agent/tools", headers=hdrs).status_code == 200


def test_confirm_and_ingest_are_passed_through(ctx: TestContext) -> None:
    seen: list[httpx.Request] = []
    _install_fake_agent(ctx, seen)
    hdrs = _register(ctx)
    ok = ctx.client.post(
        "/api/v1/agent/confirm/abc-123", json={"confirmation_token": "x" * 20}, headers=hdrs
    )
    assert ok.status_code == 200
    assert seen[-1].url.path == "/v1/confirm/abc-123"
    ing = ctx.client.post("/api/v1/agent/rag/ingest?force=true", headers=hdrs)
    assert ing.status_code == 200 and seen[-1].url.params["force"] == "true"
    bad = ctx.client.post(
        "/api/v1/agent/confirm/../../etc", json={"confirmation_token": "x" * 20}, headers=hdrs
    )
    assert bad.status_code in (404, 422)


def test_agent_outage_maps_to_503(ctx: TestContext) -> None:
    def boom(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    async def _client():  # type: ignore[no-untyped-def]
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(boom), base_url="http://agent.test"
        ) as c:
            yield c

    ctx.app.dependency_overrides[get_agent_http_client] = _client
    r = ctx.client.post("/api/v1/agent/chat", json={"message": "x"}, headers=_register(ctx))
    assert r.status_code == 503
