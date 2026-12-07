"""Phase 2 tests: successful, failed/DLQ, duplicate, rate-limited, WS, and unauthorized jobs."""

import json
import uuid
from datetime import UTC, datetime, timedelta

from app.api.v1.jobs import get_upload_rate_limiter
from app.core.rate_limiter import UploadRateLimiter
from app.core.security import hash_password
from app.repositories.job_repo import DeadLetterRecord
from tests.conftest import TestContext, make_test_artifact
from tests.test_phase2_archive_and_security import VALID_JPEG_BYTES, make_zip_bytes


def _sample_capture_zip(tag: bytes = b"scene-a") -> bytes:
    return make_zip_bytes(
        {
            "img1.jpg": VALID_JPEG_BYTES + tag,
            "img2.jpg": VALID_JPEG_BYTES + tag,
            "img3.jpg": VALID_JPEG_BYTES + tag,
        }
    )


def _register_and_headers(ctx: TestContext, email: str) -> tuple[str, dict[str, str]]:
    reg = ctx.client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": "StrongPassword123!",
            "full_name": email.split("@")[0],
        },
    ).json()
    return reg["user"]["id"], {"Authorization": f"Bearer {reg['access_token']}"}


def test_unauthorized_upload_and_cross_user_private_job_isolation(ctx: TestContext) -> None:
    zip_bytes = _sample_capture_zip()

    # 1. Anonymous caller cannot submit 3DGS job (401)
    unauth = ctx.client.post(
        "/api/v1/jobs",
        data={"name": "Anon Job", "visibility": "private"},
        files={"file": ("capture.zip", zip_bytes, "application/zip")},
    )
    assert unauth.status_code == 401

    _, headers_a = _register_and_headers(ctx, "owner@example.com")
    _, headers_b = _register_and_headers(ctx, "intruder@example.com")

    # 2. Viewer cannot create PUBLIC 3DGS asset (403)
    pub_denied = ctx.client.post(
        "/api/v1/jobs",
        headers=headers_a,
        data={"name": "Unauthorized Public Scene", "visibility": "public"},
        files={"file": ("capture.zip", zip_bytes, "application/zip")},
    )
    assert pub_denied.status_code == 403

    # 3. Owner creates private job (202 Accepted)
    created = ctx.client.post(
        "/api/v1/jobs",
        headers=headers_a,
        data={"name": "Private Courtyard", "visibility": "private"},
        files={"file": ("capture.zip", zip_bytes, "application/zip")},
    )
    assert created.status_code == 202
    job_id = created.json()["id"]

    # Source ZIP stored strictly private in raw-imagery
    stored_objs = list(ctx.storage_adapter.objects.items())
    assert len(stored_objs) == 1
    (bucket, _), obj_meta = stored_objs[0]
    assert bucket == "raw-imagery"
    assert obj_meta["is_public"] is False

    # 4. User B cannot view, cancel, fetch signed assets, or subscribe via WS to User A's job
    assert ctx.client.get(f"/api/v1/jobs/{job_id}", headers=headers_b).status_code == 404
    assert ctx.client.post(f"/api/v1/jobs/{job_id}/cancel", headers=headers_b).status_code == 404
    assert ctx.client.get(f"/api/v1/jobs/{job_id}/assets", headers=headers_b).status_code == 404

    ticket_b = ctx.client.post("/api/v1/auth/ws-ticket", headers=headers_b).json()["ticket"]
    with ctx.client.websocket_connect(f"/api/v1/ws/jobs/{job_id}?ticket={ticket_b}") as ws:
        err_msg = ws.receive_json()
        assert err_msg["error"]["code"] == "not_found"


def test_duplicate_idempotency_key_and_rate_limits(ctx: TestContext) -> None:
    _, headers = _register_and_headers(ctx, "idem@example.com")
    zip_a = _sample_capture_zip(b"alpha")
    zip_b = _sample_capture_zip(b"bravo")

    idem_headers = {**headers, "Idempotency-Key": "upload-req-001"}
    first = ctx.client.post(
        "/api/v1/jobs",
        headers=idem_headers,
        data={"name": "Bridge Scan", "visibility": "private"},
        files={"file": ("scan.zip", zip_a, "application/zip")},
    )
    assert first.status_code == 202
    first_id = first.json()["id"]
    assert first.json()["idempotent_replay"] is False

    # Duplicate submission with identical Idempotency-Key + payload returns 200 without re-queueing
    replay = ctx.client.post(
        "/api/v1/jobs",
        headers=idem_headers,
        data={"name": "Bridge Scan", "visibility": "private"},
        files={"file": ("scan.zip", zip_a, "application/zip")},
    )
    assert replay.status_code == 200
    assert replay.json()["id"] == first_id
    assert replay.json()["idempotent_replay"] is True
    assert len(ctx.storage_adapter.objects) == 1

    # Reusing same Idempotency-Key with different archive returns 409 Conflict
    conflict = ctx.client.post(
        "/api/v1/jobs",
        headers=idem_headers,
        data={"name": "Bridge Scan", "visibility": "private"},
        files={"file": ("scan.zip", zip_b, "application/zip")},
    )
    assert conflict.status_code == 409

    # Second active job hits max_concurrent_jobs_per_user (2) on a third submission -> 429
    second = ctx.client.post(
        "/api/v1/jobs",
        headers=headers,
        data={"name": "Second Active Job", "visibility": "private"},
        files={"file": ("scan2.zip", zip_b, "application/zip")},
    )
    assert second.status_code == 202

    third = ctx.client.post(
        "/api/v1/jobs",
        headers=headers,
        data={"name": "Third Concurrent Blocked", "visibility": "private"},
        files={"file": ("scan3.zip", _sample_capture_zip(b"charlie"), "application/zip")},
    )
    assert third.status_code == 429
    assert "Retry-After" in third.headers

    # Cancel queued jobs, then verify hourly rate limiter triggers 429
    assert ctx.client.post(f"/api/v1/jobs/{first_id}/cancel", headers=headers).status_code == 200
    assert (
        ctx.client.post(f"/api/v1/jobs/{second.json()['id']}/cancel", headers=headers).status_code
        == 200
    )
    # Re-cancelling a cancelled job returns 409 Conflict
    assert ctx.client.post(f"/api/v1/jobs/{first_id}/cancel", headers=headers).status_code == 409

    strict_limiter = UploadRateLimiter(cache=ctx.cache, hourly_limit=2)
    ctx.app.dependency_overrides[get_upload_rate_limiter] = lambda: strict_limiter
    rate_blocked = ctx.client.post(
        "/api/v1/jobs",
        headers=headers,
        data={"name": "Over Hourly Quota", "visibility": "private"},
        files={"file": ("scan4.zip", _sample_capture_zip(b"delta"), "application/zip")},
    )
    assert rate_blocked.status_code == 429


async def test_private_presigned_urls_vs_public_cdn_headers_and_ws_ticket_single_use(
    ctx: TestContext,
) -> None:
    await ctx.user_repo.create(
        email="ed3d@example.com",
        hashed_password=hash_password("EditorPass123!"),
        full_name="3D Editor",
        role="editor",
    )
    tok = ctx.client.post(
        "/api/v1/auth/login",
        json={"email": "ed3d@example.com", "password": "EditorPass123!"},
    ).json()["access_token"]
    ed_headers = {"Authorization": f"Bearer {tok}"}

    ctx.storage_adapter.cdn_public_base_url = "https://cdn.geo-platform.example"

    # 1. Private job -> 5-min presigned URL with `private, no-store`
    priv_job = ctx.client.post(
        "/api/v1/jobs",
        headers=ed_headers,
        data={"name": "Private Roof Inspection", "visibility": "private"},
        files={"file": ("roof.zip", _sample_capture_zip(b"priv"), "application/zip")},
    ).json()
    priv_uid = uuid.UUID(priv_job["id"])
    ctx.job_repo.jobs[priv_uid].status = "succeeded"
    ctx.job_repo.jobs[priv_uid].is_mock = True
    ctx.job_repo.jobs[priv_uid].pipeline_engine = "cpu-mock-splatfacto"
    ctx.job_repo.jobs[priv_uid].pipeline_version = "0.1.0-cpu-mock"
    ctx.job_repo.jobs[priv_uid].artifacts.append(make_test_artifact(priv_uid, is_mock=True))

    priv_assets = ctx.client.get(f"/api/v1/jobs/{priv_uid}/assets", headers=ed_headers)
    assert priv_assets.status_code == 200
    assert priv_assets.headers["Cache-Control"] == "private, no-store"
    priv_item = priv_assets.json()["assets"][0]
    assert priv_item["delivery_mode"] == "presigned_private"
    assert priv_item["cache_control"] == "private, no-store"
    assert priv_item["expires_in_seconds"] == 300

    # 2. Public job by editor -> CDN immutable URL (`public, max-age=31536000, immutable`)
    pub_job = ctx.client.post(
        "/api/v1/jobs",
        headers=ed_headers,
        data={"name": "Public City Plaza", "visibility": "public"},
        files={"file": ("plaza.zip", _sample_capture_zip(b"pub"), "application/zip")},
    ).json()
    pub_uid = uuid.UUID(pub_job["id"])
    ctx.job_repo.jobs[pub_uid].status = "succeeded"
    ctx.job_repo.jobs[pub_uid].artifacts.append(make_test_artifact(pub_uid, is_mock=False))

    pub_assets = ctx.client.get(f"/api/v1/jobs/{pub_uid}/assets")
    assert pub_assets.status_code == 200
    pub_item = pub_assets.json()["assets"][0]
    assert pub_item["delivery_mode"] == "cdn_public"
    assert pub_item["download_url"].startswith("https://cdn.geo-platform.example/")
    assert pub_item["cache_control"] == "public, max-age=31536000, immutable"

    # 3. Single-use WS ticket streams terminal snapshot once and rejects replay
    ticket = ctx.client.post("/api/v1/auth/ws-ticket", headers=ed_headers).json()["ticket"]
    with ctx.client.websocket_connect(f"/api/v1/ws/jobs/{priv_uid}?ticket={ticket}") as ws:
        snap = ws.receive_json()
        assert snap["event"] == "terminal"
        assert snap["status"] == "succeeded"
        assert snap["pipeline_version"] == "0.1.0-cpu-mock"

    # Replaying the exact same consumed ticket MUST fail with authentication_failed
    with ctx.client.websocket_connect(f"/api/v1/ws/jobs/{priv_uid}?ticket={ticket}") as ws_replay:
        err = ws_replay.receive_json()
        assert err["error"]["code"] == "authentication_failed"


async def test_failed_job_dlq_admin_retry_and_prometheus_gpu_metrics(
    ctx: TestContext,
) -> None:
    admin_user = await ctx.user_repo.create(
        email="ops@example.com",
        hashed_password=hash_password("AdminOps123!"),
        full_name="Ops Admin",
        role="admin",
    )
    tok = ctx.client.post(
        "/api/v1/auth/login",
        json={"email": admin_user.email, "password": "AdminOps123!"},
    ).json()["access_token"]
    admin_headers = {"Authorization": f"Bearer {tok}"}

    created = ctx.client.post(
        "/api/v1/jobs",
        headers=admin_headers,
        data={"name": "Failed Drone Run", "visibility": "private"},
        files={"file": ("drone.zip", _sample_capture_zip(b"fail"), "application/zip")},
    ).json()
    jid = uuid.UUID(created["id"])

    now = datetime.now(UTC)
    rec = ctx.job_repo.jobs[jid]
    rec.status = "failed"
    rec.attempt_count = 3
    rec.error_code = "gpu_runtime_error"
    rec.error_message = "CUDA OOM on attempt 3"
    rec.started_at = now - timedelta(seconds=42)
    rec.completed_at = now
    ctx.job_repo.dlq[jid] = DeadLetterRecord(
        id=uuid.uuid4(),
        job_id=jid,
        owner_id=admin_user.id,
        attempt_count=3,
        error_code="gpu_runtime_error",
        error_message="CUDA OOM on attempt 3",
        payload_snapshot={"job_id": str(jid)},
        failed_at=now,
        reviewed_at=None,
        reviewed_by=None,
        resolution_notes=None,
    )

    # Seed simulated GPU worker heartbeat in Redis
    await ctx.fake_redis.set(
        "geo:3dgs:workers:heartbeat:gpu-node-01",
        json.dumps(
            {
                "worker_id": "gpu-node-01",
                "gpu": {
                    "available": True,
                    "utilization_percent": 87.5,
                    "memory_used_mb": 11200.0,
                    "memory_total_mb": 16384.0,
                },
            }
        ),
    )

    dlq_list = ctx.client.get("/api/v1/admin/jobs/dlq?unreviewed_only=true", headers=admin_headers)
    assert dlq_list.status_code == 200
    assert len(dlq_list.json()) == 1

    # Scrape Prometheus metrics before retry
    prom = ctx.client.get("/api/v1/metrics", headers=admin_headers)
    assert prom.status_code == 200
    assert "geo_3dgs_dlq_unreviewed_total 1" in prom.text
    assert 'geo_3dgs_jobs_total{status="failed"} 1' in prom.text
    assert 'geo_3dgs_gpu_utilization_percent{worker_id="gpu-node-01"} 87.5' in prom.text

    # Admin reviews and retries DLQ job -> resets to queued and stamps reviewed_at
    retried = ctx.client.post(
        f"/api/v1/admin/jobs/{jid}/retry",
        headers=admin_headers,
        json={"resolution_notes": "Reduced max_iterations after OOM review."},
    )
    assert retried.status_code == 200
    assert retried.json()["status"] == "queued"
    assert (
        len(
            ctx.client.get(
                "/api/v1/admin/jobs/dlq?unreviewed_only=true", headers=admin_headers
            ).json()
        )
        == 0
    )
