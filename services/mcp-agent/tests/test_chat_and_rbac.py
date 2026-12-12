"""Grounded chat, permission-preserving tools, and the single-use confirmation flow."""

import io

from tests.conftest import JOB_ID, auth


def test_grounded_answer_has_citations(client) -> None:
    r = client.post(
        "/v1/chat",
        json={"message": "How does the lowest_predicted_eta routing objective work?"},
        headers=auth("viewer-token"),
    )
    assert r.status_code == 200
    body = r.json()
    assert body["citations"], body
    top = body["citations"][0]
    assert top["file_path"] == "docs/phase4-routing.md"
    assert top["chunk_id"] and top["section_heading"] and len(top["doc_sha256"]) == 64
    assert "[docs/phase4-routing.md" in body["answer"]


def test_unrelated_docs_question_admits_no_sources(client) -> None:
    r = client.post(
        "/v1/chat", json={"message": "what is zzqx plorb wumpus?"}, headers=auth("viewer-token")
    )
    assert r.json()["citations"] == []


def test_missing_or_bad_token_is_rejected(client) -> None:
    assert client.post("/v1/chat", json={"message": "hi"}).status_code == 401
    r = client.post("/v1/chat", json={"message": "hi"}, headers=auth("forged"))
    assert r.status_code == 401
    assert client.get("/v1/tools").status_code == 401


def test_tools_endpoint_separates_read_and_write(client) -> None:
    tools = {
        t["name"]: t for t in client.get("/v1/tools", headers=auth("viewer-token")).json()["tools"]
    }
    assert {n for n, t in tools.items() if t["kind"] == "read"} == {
        "search_locations",
        "compute_smart_route",
        "get_3dgs_job_status",
        "list_vision_models",
        "query_platform_docs",
    }
    assert {n for n, t in tools.items() if t["kind"] == "write"} == {
        "create_geo_feature",
        "submit_3dgs_job",
    }
    assert all(t["requires_confirmation"] for t in tools.values() if t["kind"] == "write")


def test_read_tools_forward_caller_jwt(client, gateway) -> None:
    r = client.post(
        "/v1/chat", json={"message": f"status of job {JOB_ID}"}, headers=auth("viewer-token")
    )
    assert "running" in r.json()["answer"]
    job_req = next(q for q in gateway.requests if q.url.path.endswith(JOB_ID))
    assert job_req.headers["authorization"] == "Bearer viewer-token"
    assert all(q.headers["authorization"] == "Bearer viewer-token" for q in gateway.requests)


def test_write_tool_never_runs_without_confirmation(client, gateway) -> None:
    r = client.post(
        "/v1/chat",
        json={"message": "create a feature named Cafe at 77.2, 28.6 category food"},
        headers=auth("editor-token"),
    )
    conf = r.json()["confirmation"]
    assert conf["tool"] == "create_geo_feature" and conf["confirmation_token"]
    assert conf["arguments"]["longitude"] == 77.2
    assert gateway.writes() == []


def test_confirmation_is_single_use_and_executes_via_gateway(client, gateway) -> None:
    conf = client.post(
        "/v1/chat",
        json={"message": "create a feature named Cafe at 77.2, 28.6 category food"},
        headers=auth("editor-token"),
    ).json()["confirmation"]
    url = f"/v1/confirm/{conf['action_id']}"
    ok = client.post(
        url, json={"confirmation_token": conf["confirmation_token"]}, headers=auth("editor-token")
    )
    assert ok.status_code == 200 and ok.json()["status"] == "executed"
    assert len(gateway.writes()) == 1
    assert gateway.writes()[0].headers["authorization"] == "Bearer editor-token"
    replay = client.post(
        url, json={"confirmation_token": conf["confirmation_token"]}, headers=auth("editor-token")
    )
    assert replay.status_code == 404
    assert len(gateway.writes()) == 1


def test_wrong_token_or_other_user_cannot_confirm_and_burns_action(client, gateway) -> None:
    def propose() -> dict:
        return client.post(
            "/v1/chat",
            json={"message": "create a feature named Cafe at 77.2, 28.6"},
            headers=auth("editor-token"),
        ).json()["confirmation"]

    conf = propose()
    bad = client.post(
        f"/v1/confirm/{conf['action_id']}",
        json={"confirmation_token": "x" * 40},
        headers=auth("editor-token"),
    )
    assert bad.status_code == 403
    after = client.post(
        f"/v1/confirm/{conf['action_id']}",
        json={"confirmation_token": conf["confirmation_token"]},
        headers=auth("editor-token"),
    )
    assert after.status_code == 404

    conf = propose()
    other = client.post(
        f"/v1/confirm/{conf['action_id']}",
        json={"confirmation_token": conf["confirmation_token"]},
        headers=auth("editor2-token"),
    )
    assert other.status_code == 403
    assert gateway.writes() == []


def test_viewer_is_rejected_by_gateway_rbac_not_bypassed(client, gateway) -> None:
    conf = client.post(
        "/v1/chat",
        json={"message": "create a feature named Cafe at 77.2, 28.6"},
        headers=auth("viewer-token"),
    ).json()["confirmation"]
    r = client.post(
        f"/v1/confirm/{conf['action_id']}",
        json={"confirmation_token": conf["confirmation_token"]},
        headers=auth("viewer-token"),
    )
    assert r.status_code == 403
    assert "viewer" in r.json()["error"]["message"]
    # Only the caller's own (viewer) token ever reached the gateway
    assert all(q.headers["authorization"] == "Bearer viewer-token" for q in gateway.requests)


def test_reject_discards_action(client, gateway) -> None:
    conf = client.post(
        "/v1/chat",
        json={"message": "create a feature named Cafe at 77.2, 28.6"},
        headers=auth("editor-token"),
    ).json()["confirmation"]
    url = f"/v1/confirm/{conf['action_id']}"
    r = client.post(
        url,
        json={"confirmation_token": conf["confirmation_token"], "approve": False},
        headers=auth("editor-token"),
    )
    assert r.json()["status"] == "rejected"
    assert (
        client.post(
            url,
            json={"confirmation_token": conf["confirmation_token"]},
            headers=auth("editor-token"),
        ).status_code
        == 404
    )
    assert gateway.writes() == []


def test_submit_job_requires_archive_without_burning_token(client, gateway) -> None:
    conf = client.post(
        "/v1/chat",
        json={"message": "submit a 3dgs reconstruction named Campus"},
        headers=auth("editor-token"),
    ).json()["confirmation"]
    assert conf["tool"] == "submit_3dgs_job" and conf["requires_file"] is True
    url = f"/v1/confirm/{conf['action_id']}"
    no_file = client.post(
        url, json={"confirmation_token": conf["confirmation_token"]}, headers=auth("editor-token")
    )
    assert no_file.status_code == 422
    done = client.post(
        url,
        data={"confirmation_token": conf["confirmation_token"]},
        files={"file": ("scene.zip", io.BytesIO(b"PK\x03\x04data"), "application/zip")},
        headers=auth("editor-token"),
    )
    assert done.status_code == 200 and done.json()["result"]["id"] == JOB_ID
    assert len(gateway.writes()) == 1


def test_invalid_tool_arguments_are_rejected(client, gateway) -> None:
    import pytest

    from agent.resilience import ValidationFailure
    from agent.tools.registry import validate_args

    for name, raw in [
        ("create_geo_feature", {"name": "x", "category": "c", "longitude": 500, "latitude": 0}),
        (
            "create_geo_feature",
            {"name": "x", "category": "c", "longitude": 1, "latitude": 1, "is_admin": True},
        ),
        ("get_3dgs_job_status", {"job_id": "not-a-uuid"}),
        ("search_locations", {"near_lon": 10}),
        ("delete_everything", {}),
    ]:
        with pytest.raises(ValidationFailure):
            validate_args(name, raw)


def test_rate_limit_per_user(settings, make_client) -> None:
    cfg = settings.model_copy(update={"rate_limit_per_minute": 2})
    c = make_client(cfg=cfg)
    codes = [
        c.post(
            "/v1/chat", json={"message": "docs on routing"}, headers=auth("viewer-token")
        ).status_code
        for _ in range(3)
    ]
    assert codes == [200, 200, 429]
    assert (
        c.post(
            "/v1/chat", json={"message": "docs on routing"}, headers=auth("editor-token")
        ).status_code
        == 200
    )


def test_rag_ingest_is_admin_only(client) -> None:
    assert client.post("/v1/rag/ingest", headers=auth("editor-token")).status_code == 403
    r = client.post("/v1/rag/ingest?force=true", headers=auth("admin-token"))
    assert r.status_code == 200 and r.json()["chunks_total"] > 0


def test_health_and_metrics(client) -> None:
    assert client.get("/health").json()["service"] == "mcp-agent"
    client.post("/v1/chat", json={"message": "docs on routing"}, headers=auth("viewer-token"))
    assert "agent_chat_requests_total" in client.get("/metrics").text
