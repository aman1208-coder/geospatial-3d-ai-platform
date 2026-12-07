"""Phase 3 tests for /services/inference-cv endpoints, ONNX execution, cache, and metrics."""

import io
from pathlib import Path

import fakeredis.aioredis
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from app.config import InferenceCVSettings
from app.core.cache import VersionAwareInferenceCache, build_inference_cache_key
from app.core.telemetry import InferenceTelemetryCollector
from app.main import (
    create_cv_app,
    get_inference_cache,
    get_model_registry,
    get_telemetry,
)
from app.runtimes.registry import VisionModelRegistry
from training.export_onnx import export_module_to_onnx


def _make_sample_png(width: int = 128, height: int = 96, seed: int = 7) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def cv_client(tmp_path: Path):  # type: ignore[no-untyped-def]
    fake_server = fakeredis.FakeServer()
    fake_redis = fakeredis.aioredis.FakeRedis(server=fake_server, decode_responses=True)
    cache = VersionAwareInferenceCache(redis_client=fake_redis, ttl_seconds=300)
    telemetry = InferenceTelemetryCollector()
    registry = VisionModelRegistry(model_cache_dir=str(tmp_path), allow_synthetic=True)

    application = create_cv_app()
    application.dependency_overrides[get_model_registry] = lambda: registry
    application.dependency_overrides[get_inference_cache] = lambda: cache
    application.dependency_overrides[get_telemetry] = lambda: telemetry

    with TestClient(application) as client:
        yield client, registry, cache, telemetry


def test_input_validation_limits_and_production_guard(cv_client) -> None:  # type: ignore[no-untyped-def]
    client, _, _, _ = cv_client

    # 1. Invalid magic bytes disguised as image
    bad = client.post(
        "/v1/detect",
        files={"file": ("exploit.jpg", b"not-an-image-at-all-12345", "image/jpeg")},
    )
    assert bad.status_code == 422

    # 2. Image smaller than minimum 32x32 pixels
    tiny_png = _make_sample_png(16, 16)
    small = client.post(
        "/v1/segment",
        files={"file": ("tiny.png", tiny_png, "image/png")},
    )
    assert small.status_code == 422

    # 3. Production guard forbids synthetic weights fallback
    with pytest.raises(ValidationError):
        InferenceCVSettings(
            environment="production",
            allow_synthetic_weights_fallback=True,
        )


def test_detect_segment_depth_version_trace_and_cache_isolation(cv_client) -> None:  # type: ignore[no-untyped-def]
    client, registry, _, _ = cv_client
    img_a = _make_sample_png(160, 120, seed=10)
    img_b = _make_sample_png(160, 120, seed=99)

    # 1. YOLO Detection + cache hit on second identical request
    d1 = client.post(
        "/v1/detect",
        data={"confidence_threshold": "0.35"},
        files={"file": ("scene.png", img_a, "image/png")},
    )
    assert d1.status_code == 200
    d1_json = d1.json()
    assert d1_json["model_trace"]["model_id"] == "yolo11n"
    assert d1_json["model_trace"]["cached"] is False
    assert d1_json["model_trace"]["is_mock"] is True

    d2 = client.post(
        "/v1/detect",
        data={"confidence_threshold": "0.35"},
        files={"file": ("scene.png", img_a, "image/png")},
    )
    assert d2.json()["model_trace"]["cached"] is True

    # Changing threshold OR changing image bytes OR bumping model_version causes cache MISS
    d_diff_param = client.post(
        "/v1/detect",
        data={"confidence_threshold": "0.75"},
        files={"file": ("scene.png", img_a, "image/png")},
    )
    assert d_diff_param.json()["model_trace"]["cached"] is False

    d_diff_img = client.post(
        "/v1/detect",
        data={"confidence_threshold": "0.35"},
        files={"file": ("scene2.png", img_b, "image/png")},
    )
    assert d_diff_img.json()["model_trace"]["cached"] is False

    registry.yolo.model_version = "yolo11n-finetuned-v2.0"
    d_new_ver = client.post(
        "/v1/detect",
        data={"confidence_threshold": "0.35"},
        files={"file": ("scene.png", img_a, "image/png")},
    )
    assert d_new_ver.json()["model_trace"]["cached"] is False
    assert d_new_ver.json()["model_trace"]["model_version"] == "yolo11n-finetuned-v2.0"

    # 2. SegFormer Segmentation
    s1 = client.post(
        "/v1/segment",
        files={"file": ("scene.png", img_a, "image/png")},
    )
    assert s1.status_code == 200
    s_body = s1.json()
    assert s_body["mask_downsampled_shape"] == [32, 32]
    total_ratio = sum(c["area_ratio"] for c in s_body["classes"])
    assert 0.99 <= total_ratio <= 1.01

    # 3. Depth Anything V2 Small + base64 PNG preview
    dep = client.post(
        "/v1/depth",
        data={"include_preview_png": "true"},
        files={"file": ("scene.png", img_a, "image/png")},
    )
    assert dep.status_code == 200
    dep_body = dep.json()
    assert dep_body["grid_shape"] == [16, 16]
    assert dep_body["preview_png_base64"] is not None
    assert dep_body["stats"]["max_depth"] >= dep_body["stats"]["min_depth"]

    # 4. Prometheus and JSON telemetry endpoints record exact measured latencies & cache hits
    m_json = client.get("/v1/metrics").json()
    assert m_json["cache"]["hits"] >= 1
    assert m_json["tasks"]["detect"]["requests_total"] == 5
    assert m_json["tasks"]["detect"]["p95_ms"] >= 0.0

    prom = client.get("/metrics")
    assert prom.status_code == 200
    assert "geo_cv_latency_p95_ms" in prom.text
    assert "geo_cv_cache_hits_total" in prom.text


def test_real_local_onnx_runtime_loading_without_network_downloads(
    tmp_path: Path,
) -> None:
    # Export tiny valid ONNX graphs locally and verify onnxruntime execution (`is_mock=False`)
    class TinyYoloOnnx(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 11, kernel_size=32, stride=32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.conv(x)
            return y.reshape(y.shape[0], 11, -1)

    class TinySegOnnx(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 7, kernel_size=8, stride=8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x)

    class TinyDepthOnnx(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 1, kernel_size=7, stride=7)
            self.act = torch.nn.Softplus()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.act(self.conv(x))

    export_module_to_onnx(
        module=TinyYoloOnnx(),
        dummy_input_shape=(1, 3, 640, 640),
        output_onnx_path=tmp_path / "yolo11n.onnx",
        model_id="yolo11n",
        model_version="onnx-test-v1",
        task="detect",
        license_name="AGPL-3.0",
    )
    export_module_to_onnx(
        module=TinySegOnnx(),
        dummy_input_shape=(1, 3, 512, 512),
        output_onnx_path=tmp_path / "segformer_b0.onnx",
        model_id="segformer-b0",
        model_version="onnx-test-v1",
        task="segment",
        license_name="NVIDIA",
    )
    export_module_to_onnx(
        module=TinyDepthOnnx(),
        dummy_input_shape=(1, 3, 518, 518),
        output_onnx_path=tmp_path / "depth_anything_v2_small.onnx",
        model_id="depth-v2-small",
        model_version="onnx-test-v1",
        task="depth",
        license_name="Apache-2.0",
    )

    # Disable synthetic fallback to prove real ONNX Runtime execution is used
    reg = VisionModelRegistry(model_cache_dir=str(tmp_path), allow_synthetic=False)
    assert reg.all_ready is True
    assert reg.yolo.is_mock is False and reg.yolo.backend == "onnxruntime"
    assert reg.segformer.is_mock is False and reg.segformer.backend == "onnxruntime"
    assert reg.depth.is_mock is False and reg.depth.backend == "onnxruntime"

    sample_rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    reg.yolo.predict(sample_rgb, confidence_threshold=0.5)
    dom, _, mask = reg.segformer.segment(sample_rgb)
    assert isinstance(dom, str) and len(mask) == 32
    stats, grid, _ = reg.depth.estimate(sample_rgb)
    assert stats.max_depth >= 0.0 and len(grid) == 16

    k1, _ = build_inference_cache_key(
        task="detect",
        input_sha256="abc",
        preprocessing_config=reg.yolo.preprocessing_config,
        model_id=reg.yolo.model_id,
        model_version="v1",
        weights_sha256=reg.yolo.weights_sha256,
        params={},
    )
    k2, _ = build_inference_cache_key(
        task="detect",
        input_sha256="abc",
        preprocessing_config=reg.yolo.preprocessing_config,
        model_id=reg.yolo.model_id,
        model_version="v2",
        weights_sha256=reg.yolo.weights_sha256,
        params={},
    )
    assert k1 != k2
