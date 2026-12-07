"""Baseline scaffold verification test for mcp-agent."""

from fastapi.testclient import TestClient

from agent.server import app, ping


def test_mcp_scaffold() -> None:
    assert ping() == "pong"
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["service"] == "mcp-agent"
