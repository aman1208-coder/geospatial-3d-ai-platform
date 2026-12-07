"""Baseline scaffold verification test for workers-3dgs."""

from worker.celery_app import ping


def test_worker_ping_scaffold() -> None:
    result = ping()
    assert result["status"] == "ok"
    assert result["worker"] == "workers-3dgs"
