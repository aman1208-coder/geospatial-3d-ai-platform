"""Baseline scaffold verification test for inference-cv."""

from fastapi.testclient import TestClient

from app.main import app


def test_healthcheck_scaffold() -> None:
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["service"] == "inference-cv"
