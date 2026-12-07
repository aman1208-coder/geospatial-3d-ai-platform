"""Independently deployable Computer Vision inference service (YOLO, SegFormer, Depth)."""

import asyncio
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, File, Form, Response, UploadFile, status
from fastapi.responses import PlainTextResponse

from app import __version__
from app.config import settings
from app.core.cache import VersionAwareInferenceCache, build_inference_cache_key
from app.core.exceptions import InvalidImageError, register_cv_exception_handlers
from app.core.telemetry import InferenceTelemetryCollector
from app.core.validation import ValidatedImage, read_and_validate_image
from app.runtimes.base import SYNTHETIC_DEV_WARNING
from app.runtimes.registry import VisionModelRegistry
from app.schemas.vision import (
    DepthEstimationResponse,
    DetectionResponse,
    ModelsCatalogResponse,
    ModelTrace,
    SegmentationResponse,
)

_default_registry: VisionModelRegistry | None = None
_default_cache: VersionAwareInferenceCache | None = None
_default_telemetry = InferenceTelemetryCollector()


def get_model_registry() -> VisionModelRegistry:
    global _default_registry
    if _default_registry is None:
        _default_registry = VisionModelRegistry()
    return _default_registry


def get_inference_cache() -> VersionAwareInferenceCache:
    global _default_cache
    if _default_cache is None:
        _default_cache = VersionAwareInferenceCache()
    return _default_cache


def get_telemetry() -> InferenceTelemetryCollector:
    return _default_telemetry


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    get_model_registry()
    yield
    if _default_cache is not None:
        await _default_cache.close()


def create_cv_app() -> FastAPI:
    application = FastAPI(
        title="Geospatial Platform - CV Inference Service",
        version=__version__,
        description=(
            "Decoupled vision microservice for YOLO11 detection, SegFormer semantic "
            "segmentation, and Depth Anything V2 monocular depth estimation."
        ),
        lifespan=lifespan,
    )
    register_cv_exception_handlers(application)

    @application.get("/health", tags=["system"])
    async def healthcheck() -> dict[str, object]:
        return {
            "status": "ok",
            "service": "inference-cv",
            "worker_instance_id": settings.worker_instance_id,
            "version": __version__,
            "runtimes": [
                "object-detection-yolo",
                "semantic-segmentation-segformer",
                "monocular-depth-estimation",
            ],
        }

    @application.get("/health/ready", tags=["system"])
    async def readiness(
        response: Response,
        registry: VisionModelRegistry = Depends(get_model_registry),
        telemetry: InferenceTelemetryCollector = Depends(get_telemetry),
    ) -> dict[str, object]:
        ready = registry.all_ready
        if not ready:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {
            "status": "ready" if ready else "not_ready",
            "service": "inference-cv",
            "worker_instance_id": settings.worker_instance_id,
            "inflight_requests": telemetry.inflight,
            "models": [m.model_dump() for m in registry.catalog().models],
        }

    @application.get("/v1/models", response_model=ModelsCatalogResponse, tags=["models"])
    async def list_loaded_models(
        registry: VisionModelRegistry = Depends(get_model_registry),
    ) -> ModelsCatalogResponse:
        return registry.catalog()

    @application.post("/v1/detect", response_model=DetectionResponse, tags=["inference"])
    async def detect_objects(
        file: UploadFile = File(..., description="JPEG, PNG, or WebP image"),
        confidence_threshold: float = Form(default=0.25, ge=0.01, le=0.99),
        iou_threshold: float = Form(default=0.45, ge=0.05, le=0.95),
        classes_csv: str | None = Form(default=None, max_length=500),
        bypass_cache: bool = Form(default=False),
        registry: VisionModelRegistry = Depends(get_model_registry),
        cache: VersionAwareInferenceCache = Depends(get_inference_cache),
        telemetry: InferenceTelemetryCollector = Depends(get_telemetry),
    ) -> DetectionResponse:
        telemetry.inflight += 1
        t0 = time.perf_counter()
        try:
            img = await _validate_upload(file)
            allowed = (
                {c.strip() for c in classes_csv.split(",") if c.strip()} if classes_csv else None
            )
            params: dict[str, Any] = {
                "conf": round(confidence_threshold, 4),
                "iou": round(iou_threshold, 4),
                "classes": sorted(allowed) if allowed else None,
            }
            yolo = registry.yolo
            cache_key, preproc_hash = build_inference_cache_key(
                task="detect",
                input_sha256=img.sha256,
                preprocessing_config=yolo.preprocessing_config,
                model_id=yolo.model_id,
                model_version=yolo.model_version,
                weights_sha256=yolo.weights_sha256,
                params=params,
            )

            if not bypass_cache:
                cached = await cache.get(cache_key)
                if cached is not None:
                    elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)
                    cached["model_trace"]["cached"] = True
                    cached["model_trace"]["inference_ms"] = elapsed_ms
                    telemetry.record_success("detect", elapsed_ms)
                    return DetectionResponse.model_validate(cached)

            detections = await asyncio.to_thread(
                yolo.predict,
                img.rgb,
                confidence_threshold=confidence_threshold,
                iou_threshold=iou_threshold,
                allowed_classes=allowed,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)
            resp = DetectionResponse(
                image_width=img.width,
                image_height=img.height,
                input_sha256=img.sha256,
                confidence_threshold=confidence_threshold,
                iou_threshold=iou_threshold,
                count=len(detections),
                detections=detections,
                model_trace=ModelTrace(
                    task="detect",
                    model_id=yolo.model_id,
                    model_version=yolo.model_version,
                    weights_sha256=yolo.weights_sha256,
                    weights_source=yolo.weights_source,
                    license=yolo.license_name,
                    backend=yolo.backend,  # type: ignore[arg-type]
                    device=yolo.device,
                    preprocessing_hash=preproc_hash,
                    is_mock=yolo.is_mock,
                    cached=False,
                    inference_ms=elapsed_ms,
                ),
                warning=SYNTHETIC_DEV_WARNING if yolo.is_mock else None,
            )
            await cache.set(cache_key, resp.model_dump(mode="json"))
            telemetry.record_success("detect", elapsed_ms)
            return resp
        except Exception:
            telemetry.record_error("detect")
            raise
        finally:
            telemetry.inflight = max(0, telemetry.inflight - 1)

    @application.post("/v1/segment", response_model=SegmentationResponse, tags=["inference"])
    async def segment_image(
        file: UploadFile = File(..., description="JPEG, PNG, or WebP image"),
        bypass_cache: bool = Form(default=False),
        registry: VisionModelRegistry = Depends(get_model_registry),
        cache: VersionAwareInferenceCache = Depends(get_inference_cache),
        telemetry: InferenceTelemetryCollector = Depends(get_telemetry),
    ) -> SegmentationResponse:
        telemetry.inflight += 1
        t0 = time.perf_counter()
        try:
            img = await _validate_upload(file)
            seg = registry.segformer
            cache_key, preproc_hash = build_inference_cache_key(
                task="segment",
                input_sha256=img.sha256,
                preprocessing_config=seg.preprocessing_config,
                model_id=seg.model_id,
                model_version=seg.model_version,
                weights_sha256=seg.weights_sha256,
                params={},
            )

            if not bypass_cache:
                cached = await cache.get(cache_key)
                if cached is not None:
                    elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)
                    cached["model_trace"]["cached"] = True
                    cached["model_trace"]["inference_ms"] = elapsed_ms
                    telemetry.record_success("segment", elapsed_ms)
                    return SegmentationResponse.model_validate(cached)

            dominant, summaries, small_mask = await asyncio.to_thread(seg.segment, img.rgb)
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)
            resp = SegmentationResponse(
                image_width=img.width,
                image_height=img.height,
                input_sha256=img.sha256,
                dominant_class=dominant,
                classes=summaries,
                mask_downsampled_shape=[len(small_mask), len(small_mask[0])],
                mask_downsampled=small_mask,
                model_trace=ModelTrace(
                    task="segment",
                    model_id=seg.model_id,
                    model_version=seg.model_version,
                    weights_sha256=seg.weights_sha256,
                    weights_source=seg.weights_source,
                    license=seg.license_name,
                    backend=seg.backend,  # type: ignore[arg-type]
                    device=seg.device,
                    preprocessing_hash=preproc_hash,
                    is_mock=seg.is_mock,
                    cached=False,
                    inference_ms=elapsed_ms,
                ),
                warning=SYNTHETIC_DEV_WARNING if seg.is_mock else None,
            )
            await cache.set(cache_key, resp.model_dump(mode="json", by_alias=True))
            telemetry.record_success("segment", elapsed_ms)
            return resp
        except Exception:
            telemetry.record_error("segment")
            raise
        finally:
            telemetry.inflight = max(0, telemetry.inflight - 1)

    @application.post("/v1/depth", response_model=DepthEstimationResponse, tags=["inference"])
    async def estimate_depth(
        file: UploadFile = File(..., description="JPEG, PNG, or WebP image"),
        include_preview_png: bool = Form(default=False),
        bypass_cache: bool = Form(default=False),
        registry: VisionModelRegistry = Depends(get_model_registry),
        cache: VersionAwareInferenceCache = Depends(get_inference_cache),
        telemetry: InferenceTelemetryCollector = Depends(get_telemetry),
    ) -> DepthEstimationResponse:
        telemetry.inflight += 1
        t0 = time.perf_counter()
        try:
            img = await _validate_upload(file)
            depth_rt = registry.depth
            cache_key, preproc_hash = build_inference_cache_key(
                task="depth",
                input_sha256=img.sha256,
                preprocessing_config=depth_rt.preprocessing_config,
                model_id=depth_rt.model_id,
                model_version=depth_rt.model_version,
                weights_sha256=depth_rt.weights_sha256,
                params={"preview": include_preview_png},
            )

            if not bypass_cache:
                cached = await cache.get(cache_key)
                if cached is not None:
                    elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)
                    cached["model_trace"]["cached"] = True
                    cached["model_trace"]["inference_ms"] = elapsed_ms
                    telemetry.record_success("depth", elapsed_ms)
                    return DepthEstimationResponse.model_validate(cached)

            stats, grid, preview_b64 = await asyncio.to_thread(
                depth_rt.estimate,
                img.rgb,
                include_preview_png=include_preview_png,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)
            resp = DepthEstimationResponse(
                image_width=img.width,
                image_height=img.height,
                input_sha256=img.sha256,
                stats=stats,
                grid_shape=[len(grid), len(grid[0])],
                depth_grid=grid,
                preview_png_base64=preview_b64,
                model_trace=ModelTrace(
                    task="depth",
                    model_id=depth_rt.model_id,
                    model_version=depth_rt.model_version,
                    weights_sha256=depth_rt.weights_sha256,
                    weights_source=depth_rt.weights_source,
                    license=depth_rt.license_name,
                    backend=depth_rt.backend,  # type: ignore[arg-type]
                    device=depth_rt.device,
                    preprocessing_hash=preproc_hash,
                    is_mock=depth_rt.is_mock,
                    cached=False,
                    inference_ms=elapsed_ms,
                ),
                warning=SYNTHETIC_DEV_WARNING if depth_rt.is_mock else None,
            )
            await cache.set(cache_key, resp.model_dump(mode="json"))
            telemetry.record_success("depth", elapsed_ms)
            return resp
        except Exception:
            telemetry.record_error("depth")
            raise
        finally:
            telemetry.inflight = max(0, telemetry.inflight - 1)

    @application.get("/v1/metrics", tags=["metrics"])
    async def get_metrics_json(
        cache: VersionAwareInferenceCache = Depends(get_inference_cache),
        telemetry: InferenceTelemetryCollector = Depends(get_telemetry),
    ) -> dict[str, Any]:
        return telemetry.snapshot(cache_hits=cache.hits, cache_misses=cache.misses)

    @application.get("/metrics", response_class=PlainTextResponse, tags=["metrics"])
    async def get_prometheus_metrics(
        cache: VersionAwareInferenceCache = Depends(get_inference_cache),
        telemetry: InferenceTelemetryCollector = Depends(get_telemetry),
    ) -> PlainTextResponse:
        snap = telemetry.snapshot(cache_hits=cache.hits, cache_misses=cache.misses)
        wid = settings.worker_instance_id
        lines = [
            "# HELP geo_cv_inflight_requests Active concurrent vision inference requests",
            "# TYPE geo_cv_inflight_requests gauge",
            f'geo_cv_inflight_requests{{worker="{wid}"}} {snap["inflight_requests"]}',
            "# HELP geo_cv_cache_hits_total Version-aware inference cache hits",
            "# TYPE geo_cv_cache_hits_total counter",
            f'geo_cv_cache_hits_total{{worker="{wid}"}} {snap["cache"]["hits"]}',
            "# HELP geo_cv_cache_misses_total Version-aware inference cache misses",
            "# TYPE geo_cv_cache_misses_total counter",
            f'geo_cv_cache_misses_total{{worker="{wid}"}} {snap["cache"]["misses"]}',
        ]
        for task_name, t_stats in snap["tasks"].items():
            lbl = f'worker="{wid}",task="{task_name}"'
            lines.extend(
                [
                    f"geo_cv_requests_total{{{lbl}}} {t_stats['requests_total']}",
                    f"geo_cv_errors_total{{{lbl}}} {t_stats['errors_total']}",
                    f"geo_cv_latency_p50_ms{{{lbl}}} {t_stats['p50_ms']}",
                    f"geo_cv_latency_p95_ms{{{lbl}}} {t_stats['p95_ms']}",
                    f"geo_cv_latency_p99_ms{{{lbl}}} {t_stats['p99_ms']}",
                ]
            )
        gpu = snap["gpu"]
        lines.extend(
            [
                f'geo_cv_gpu_available{{worker="{wid}"}} {1 if gpu["available"] else 0}',
                f'geo_cv_gpu_utilization_percent{{worker="{wid}"}} {gpu["utilization_percent"]}',
                f'geo_cv_gpu_memory_allocated_mb{{worker="{wid}"}} {gpu["memory_allocated_mb"]}',
                f'geo_cv_gpu_memory_total_mb{{worker="{wid}"}} {gpu["memory_total_mb"]}',
            ]
        )
        return PlainTextResponse(
            content="\n".join(lines) + "\n",
            media_type="text/plain; version=0.0.4",
            headers={"Cache-Control": "no-store"},
        )

    return application


async def _validate_upload(file: UploadFile) -> ValidatedImage:
    if not file.filename:
        raise InvalidImageError("Image upload filename is missing.")
    return await read_and_validate_image(
        file,
        max_bytes=settings.max_image_bytes,
        min_dim=settings.min_image_dim,
        max_dim=settings.max_image_dim,
        max_pixels=settings.max_image_pixels,
    )


app = create_cv_app()
