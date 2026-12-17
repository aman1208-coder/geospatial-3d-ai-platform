"""Gateway Phase 5 AI Copilot proxy tests: tool catalog, chat forwarding, RBAC, and 503."""

import httpx

from app.api.v1.agent import get_mcp_agent_client
from app.clients.mcp_agent_client import MCPAgentClient
from app.core.security import hash_password
from tests.conftest import TestContext


async def test_gateway_agent_proxy_forwarding_rbac_and_resilience(ctx: TestContext) -> None:
    seen_auth_headers: list[str | None] = []
    outage = {"down": False}

    def handler(request: httpx.Request) -> httpx.Response:
        if outage["down"]:
            return httpx.Response(503, json={"detail": "MCP agent offline"})
        seen_auth_headers.append(request.headers.get("Authorization"))
        if request.url.path == "/v1/tools":
            return httpx.Response(200, json={"mcp_server": "geo-platform-mcp", "allowed_tools": []})
        if request.url.path == "/v1/benchmarks":
            return httpx.Response(
                200,
                json={"available": True, "finetuned_model": {"spatial_correctness_pct": 96.69}},
            )
        if request.url.path == "/v1/chat":
            return httpx.Response(
                200,
                json={"request_id": "r-1", "answer": "Grounded response", "is_simulated": True},
            )
        if request.url.path == "/v1/confirm":
            return httpx.Response(
                200, json={"status": "executed", "tool_name": "create_point_feature"}
            )
        if request.url.path == "/v1/audit/recent":
            return httpx.Response(200, json={"events": [{"event_id": "aud-1"}]})
        return httpx.Response(404)

    http_c = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    agent_client = MCPAgentClient(base_url="http://mcp-test", http_client=http_c)
    ctx.app.dependency_overrides[get_mcp_agent_client] = lambda: agent_client

    try:
        reg = ctx.client.post(
            "/api/v1/auth/register",
            json={
                "email": "copilotuser@example.com",
                "password": "StrongPassword123!",
                "full_name": "Copilot User",
            },
        ).json()
        user_hdrs = {"Authorization": f"Bearer {reg['access_token']}"}

        await ctx.user_repo.create(
            email="copilotadmin@example.com",
            hashed_password=hash_password("AdminPass123!"),
            full_name="Copilot Admin",
            role="admin",
        )
        adm_tok = ctx.client.post(
            "/api/v1/auth/login",
            json={"email": "copilotadmin@example.com", "password": "AdminPass123!"},
        ).json()["access_token"]
        admin_hdrs = {"Authorization": f"Bearer {adm_tok}"}

        assert ctx.client.get("/api/v1/agent/tools").status_code == 200
        assert ctx.client.get("/api/v1/agent/benchmarks").json()["available"] is True

        r_chat = ctx.client.post(
            "/api/v1/agent/chat",
            json={"message": "What is the prediction staleness TTL?"},
            headers=user_hdrs,
        )
        assert r_chat.status_code == 200
        assert seen_auth_headers[-1] == user_hdrs["Authorization"]

        # Unauthenticated confirm blocked by gateway (401)
        confirm_body = {
            "tool_name": "create_point_feature",
            "arguments": {},
            "confirmation_token": "cfm_123456",
        }
        assert ctx.client.post("/api/v1/agent/confirm", json=confirm_body).status_code == 401
        r_conf = ctx.client.post(
            "/api/v1/agent/confirm",
            json=confirm_body,
            headers=user_hdrs,
        )
        assert r_conf.status_code == 200 and r_conf.json()["status"] == "executed"

        # Non-admin blocked from audit log (403); admin allowed (200)
        assert ctx.client.get("/api/v1/agent/audit", headers=user_hdrs).status_code == 403
        assert ctx.client.get("/api/v1/agent/audit", headers=admin_hdrs).status_code == 200

        # Upstream outage returns 503 via CircuitBreaker
        outage["down"] = True
        assert (
            ctx.client.post(
                "/api/v1/agent/chat",
                json={"message": "Explain RAG citations"},
            ).status_code
            == 503
        )
    finally:
        ctx.app.dependency_overrides.pop(get_mcp_agent_client, None)
        await http_c.aclose()
