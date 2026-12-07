"""Baseline scaffold verification test for ml-routing."""

from fastapi.testclient import TestClient

from routing.main import app


def test_healthcheck_scaffold() -> None:
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["service"] == "ml-routing"
