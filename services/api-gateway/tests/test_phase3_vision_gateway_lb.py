"""Tests for gateway VisionWorkerPool health-aware load balancing, failover, and RBAC."""

import struct
import zlib

import httpx

from app.api.v1.vision import get_vision_pool
from app.clients.vision_pool import VisionWorkerPool
from app.core.security import hash_password
from tests.conftest import TestContext


def _tiny_png(width: int = 64, height: int = 64) -> bytes:
    """Build a valid RGB PNG using pure stdlib (keeping api-gateway free of PIL/numpy)."""

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw_rows = b"".join(b"\x00" + (b"\x10\x20\x30" * width) for _ in range(height))
    idat = zlib.compress(raw_rows)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


async def test_vision_worker_pool_failover_and_admin_metrics(ctx: TestContext) -> None:
    # Register viewer and seed admin
    reg = ctx.client.post(
        "/api/v1/auth/register",
        json={
            "email": "cvuser@example.com",
            "password": "StrongPassword123!",
            "full_name": "CV Analyst",
        },
    ).json()
    user_headers = {"Authorization": f"Bearer {reg['access_token']}"}

    await ctx.user_repo.create(
        email="cvadmin@example.com",
        hashed_password=hash_password("AdminPass123!"),
        full_name="CV Admin",
        role="admin",
    )
    adm_tok = ctx.client.post(
        "/api/v1/auth/login",
        json={"email": "cvadmin@example.com", "password": "AdminPass123!"},
    ).json()["access_token"]
    admin_headers = {"Authorization": f"Bearer {adm_tok}"}

    call_log: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        host_origin = f"{request.url.scheme}://{request.url.host}:{request.url.port}"
        call_log.append(f"{host_origin}{request.url.path}")
        # Simulate replica 1 failing with 503 so load balancer fails over to replica 2
        if "cv-1" in request.url.host:
            return httpx.Response(503, json={"error": {"message": "GPU busy"}})

        if request.url.path == "/v1/metrics":
            return httpx.Response(
                200,
                json={
                    "inflight_requests": 0,
                    "cache": {"hits": 3, "misses": 1, "hit_ratio": 0.75},
                    "tasks": {"detect": {"requests_total": 4, "errors_total": 0, "p95_ms": 14.2}},
                },
            )
        return httpx.Response(
            200,
            json={
                "image_width": 64,
                "image_height": 64,
                "input_sha256": "aa" * 32,
                "confidence_threshold": 0.25,
                "iou_threshold": 0.45,
                "count": 1,
                "detections": [],
                "model_trace": {
                    "task": "detect",
                    "model_id": "yolo11n",
                    "model_version": "yolo11n-8.3.40",
                    "weights_sha256": "bb" * 32,
                    "weights_source": "onnx_local",
                    "license": "AGPL-3.0",
                    "backend": "onnxruntime",
                    "device": "cpu",
                    "preprocessing_hash": "1234abcd",
                    "is_mock": False,
                    "cached": False,
                    "inference_ms": 11.4,
                },
            },
        )

    pool = VisionWorkerPool(
        upstreams=["http://cv-1:8001", "http://cv-2:8001"],
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    ctx.app.dependency_overrides[get_vision_pool] = lambda: pool

    # 1. Unauthenticated caller rejected (401)
    unauth = ctx.client.post(
        "/api/v1/vision/detect",
        files={"file": ("test.png", _tiny_png(), "image/png")},
    )
    assert unauth.status_code == 401

    # 2. First request hits cv-1 (503) -> automatically fails over to cv-2 (200)
    resp1 = ctx.client.post(
        "/api/v1/vision/detect",
        headers=user_headers,
        files={"file": ("test.png", _tiny_png(), "image/png")},
    )
    assert resp1.status_code == 200
    assert resp1.headers["X-CV-Worker"] == "http://cv-2:8001"
    assert call_log[:2] == ["http://cv-1:8001/v1/detect", "http://cv-2:8001/v1/detect"]

    # 3. Second request routes straight to healthy cv-2 first (skipping degraded cv-1)
    call_log.clear()
    resp2 = ctx.client.post(
        "/api/v1/vision/detect",
        headers=user_headers,
        files={"file": ("test.png", _tiny_png(), "image/png")},
    )
    assert resp2.status_code == 200
    assert call_log == ["http://cv-2:8001/v1/detect"]

    # 4. Viewer forbidden from cluster metrics (403); Admin allowed (200)
    assert ctx.client.get("/api/v1/vision/metrics", headers=user_headers).status_code == 403
    adm_metrics = ctx.client.get("/api/v1/vision/metrics", headers=admin_headers)
    assert adm_metrics.status_code == 200
    assert adm_metrics.json()["load_balancer"]["healthy_workers"] == 1
