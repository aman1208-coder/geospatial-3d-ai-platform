"""Full MCP protocol execution over the real /mcp streamable-HTTP endpoint.

A genuine MCP client performs the JSON-RPC lifecycle (initialize handshake, tools/list,
tools/call) against a live uvicorn server whose gateway is a mocked transport.
"""

import json
import socket
import threading
import time
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
import uvicorn
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from agent.gateway_client import GatewayClient
from agent.llm.mock import MockLLMAdapter
from agent.resilience import CircuitBreaker
from agent.server import build_runtime, create_app
from agent.state import InMemoryStateStore
from tests.conftest import JOB_ID, FakeGateway

pytestmark = pytest.mark.asyncio

ALLOWLIST = {
    "search_locations",
    "compute_smart_route",
    "get_3dgs_job_status",
    "list_vision_models",
    "query_platform_docs",
    "create_geo_feature",
    "submit_3dgs_job",
}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def live_server(settings: Any, gateway: FakeGateway) -> Iterator[str]:
    http = httpx.AsyncClient(
        transport=httpx.MockTransport(gateway.handler), base_url="http://gateway.test"
    )
    gw = GatewayClient("http://gateway.test", 5, CircuitBreaker("gw", 5, 30), client=http)
    runtime = build_runtime(settings, store=InMemoryStateStore(), gateway=gw, llm=MockLLMAdapter())
    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(
            create_app(settings, runtime), host="127.0.0.1", port=port, log_level="warning"
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    assert server.started, "uvicorn failed to start"
    try:
        yield f"http://127.0.0.1:{port}/mcp/"
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def _payload(result: Any) -> dict[str, Any]:
    assert not result.isError, result
    return json.loads(result.content[0].text)


async def test_initialize_list_and_call_read_tools(live_server: str, gateway: FakeGateway) -> None:
    headers = {"Authorization": "Bearer viewer-token"}
    async with streamablehttp_client(live_server, headers=headers) as (read, write, _sid):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            assert init.serverInfo.name == "geo-platform-mcp"
            assert init.capabilities.tools is not None

            tools = {t.name: t for t in (await session.list_tools()).tools}
            assert set(tools) == ALLOWLIST
            schema = tools["create_geo_feature"].inputSchema
            assert schema["required"] == ["args"]
            assert schema["$defs"]["CreateGeoFeatureArgs"]["additionalProperties"] is False

            docs = _payload(
                await session.call_tool(
                    "query_platform_docs",
                    {"args": {"query": "lowest_predicted_eta LSTM XGBoost fallback"}},
                )
            )
            assert docs["results"][0]["file_path"] == "docs/phase4-routing.md"
            assert docs["results"][0]["chunk_id"]

            found = _payload(
                await session.call_tool("search_locations", {"args": {"q": "library"}})
            )
            assert found["results"][0]["name"] == "Library"

            job = _payload(
                await session.call_tool("get_3dgs_job_status", {"args": {"job_id": JOB_ID}})
            )
            assert job["status"] == "running" and job["progress_percent"] == 42

    # The caller's own bearer reached the gateway on every tool call (no elevated token).
    tool_reqs = [r for r in gateway.requests if r.url.path != "/api/v1/auth/me"]
    assert tool_reqs
    assert all(r.headers["authorization"] == "Bearer viewer-token" for r in gateway.requests)


async def test_write_tool_over_mcp_only_proposes(live_server: str, gateway: FakeGateway) -> None:
    headers = {"Authorization": "Bearer editor-token"}
    async with streamablehttp_client(live_server, headers=headers) as (read, write, _sid):
        async with ClientSession(read, write) as session:
            await session.initialize()
            out = _payload(
                await session.call_tool(
                    "create_geo_feature",
                    {
                        "args": {
                            "name": "Cafe",
                            "category": "food",
                            "longitude": 77.2,
                            "latitude": 28.6,
                        }
                    },
                )
            )
    assert out["status"] == "confirmation_required"
    assert out["action_id"] and out["confirmation_token"]
    assert gateway.writes() == []  # nothing executed without REST confirmation


async def test_invalid_arguments_rejected_by_protocol_validation(live_server: str) -> None:
    headers = {"Authorization": "Bearer viewer-token"}
    async with streamablehttp_client(live_server, headers=headers) as (read, write, _sid):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(
                "create_geo_feature",
                {"args": {"name": "x", "category": "c", "longitude": 999, "latitude": 0}},
            )
    assert result.isError is True


async def test_missing_or_forged_bearer_is_denied(live_server: str, gateway: FakeGateway) -> None:
    async with streamablehttp_client(live_server) as (read, write, _sid):
        async with ClientSession(read, write) as session:
            await session.initialize()
            anon = _payload(await session.call_tool("search_locations", {"args": {"q": "library"}}))
    assert anon["code"] == "authentication_required"

    async with streamablehttp_client(live_server, headers={"Authorization": "Bearer forged"}) as (
        read,
        write,
        _sid,
    ):
        async with ClientSession(read, write) as session:
            await session.initialize()
            forged = _payload(
                await session.call_tool("search_locations", {"args": {"q": "library"}})
            )
    assert forged["code"] == "authentication_required"
    assert [r for r in gateway.requests if r.url.path == "/api/v1/search"] == []
