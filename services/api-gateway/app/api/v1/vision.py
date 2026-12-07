"""Authenticated gateway endpoints routing Computer Vision requests across healthy CV workers."""

import time
import uuid
from typing import Any

from fastapi import APIRouter, Depends, File, Form, Response, UploadFile
from redis.exceptions import RedisError

from app.api.v1.auth import get_cache_manager, get_current_user, require_roles
from app.clients.redis_client import CacheManager
from app.clients.vision_pool import VisionWorkerPool, vision_worker_pool
from app.config import settings
from app.core.exceptions import (
    PayloadTooLargeError,
    RateLimitExceededError,
    ValidationAppError,
)
from app.db.models.user import User, UserRole

router = APIRouter(prefix="/vision", tags=["computer-vision"])
require_admin = require_roles(UserRole.ADMIN.value)

_local_vision_minute_counts: dict[tuple[str, int], int] = {}


def get_vision_pool() -> VisionWorkerPool:
    return vision_worker_pool


async def _enforce_vision_rate_limit(user_id: uuid.UUID, cache: CacheManager) -> None:
    now = int(time.time())
    minute_bucket = now // 60
    retry_after = max(1, (minute_bucket + 1) * 60 - now)
    limit = settings.vision_rate_limit_per_minute
    key = f"geo:rl:vision:min:{user_id}:{minute_bucket}"

    if cache.breaker.state != "open":
        try:
            cnt = int(await cache.client.incr(key))
            if cnt == 1:
                await cache.client.expire(key, retry_after + 2)
            if cnt > limit:
                raise RateLimitExceededError(
                    f"Vision inference rate limit exceeded ({limit} requests/min).",
                    retry_after_seconds=retry_after,
                )
            return
        except RateLimitExceededError:
            raise
        except (OSError, TimeoutError, RedisError):
            pass

    stale = [k for k in _local_vision_minute_counts if k[1] < minute_bucket]
    for k in stale:
        _local_vision_minute_counts.pop(k, None)
    bkey = (str(user_id), minute_bucket)
    cur = _local_vision_minute_counts.get(bkey, 0) + 1
    _local_vision_minute_counts[bkey] = cur
    if cur > limit:
        raise RateLimitExceededError(
            f"Vision inference rate limit exceeded ({limit} requests/min).",
            retry_after_seconds=retry_after,
        )


async def _read_bounded_image(upload: UploadFile) -> tuple[bytes, str, str]:
    filename = upload.filename or "capture.jpg"
    content_type = upload.content_type or "application/octet-stream"
    buf = bytearray()
    max_b = settings.vision_max_image_bytes

    while True:
        chunk = await upload.read(64 * 1024)
        if not chunk:
            break
        if len(buf) + len(chunk) > max_b:
            raise PayloadTooLargeError(
                f"Uploaded image exceeds maximum allowed size of {max_b} bytes."
            )
        buf.extend(chunk)

    if len(buf) < 16:
        raise ValidationAppError("Uploaded image file is empty or truncated.")
    return bytes(buf), filename, content_type


@router.get("/models")
async def list_vision_models(
    response: Response,
    _user: User = Depends(get_current_user),
    pool: VisionWorkerPool = Depends(get_vision_pool),
) -> dict[str, Any]:
    payload, worker_url = await pool.forward_get_json("/v1/models")
    response.headers["X-CV-Worker"] = worker_url
    response.headers["Cache-Control"] = "private, max-age=30"
    return payload


@router.post("/detect")
async def gateway_detect_objects(
    response: Response,
    file: UploadFile = File(..., description="JPEG, PNG, or WebP image"),
    confidence_threshold: float = Form(default=0.25, ge=0.01, le=0.99),
    iou_threshold: float = Form(default=0.45, ge=0.05, le=0.95),
    classes_csv: str | None = Form(default=None, max_length=500),
    bypass_cache: bool = Form(default=False),
    actor: User = Depends(get_current_user),
    cache: CacheManager = Depends(get_cache_manager),
    pool: VisionWorkerPool = Depends(get_vision_pool),
) -> dict[str, Any]:
    await _enforce_vision_rate_limit(actor.id, cache)
    raw_bytes, filename, content_type = await _read_bounded_image(file)
    fields: dict[str, str] = {
        "confidence_threshold": str(confidence_threshold),
        "iou_threshold": str(iou_threshold),
        "bypass_cache": "true" if bypass_cache else "false",
    }
    if classes_csv:
        fields["classes_csv"] = classes_csv

    payload, worker_url = await pool.forward_multipart_inference(
        path="/v1/detect",
        filename=filename,
        content_type=content_type,
        image_bytes=raw_bytes,
        form_fields=fields,
    )
    response.headers["X-CV-Worker"] = worker_url
    response.headers["Cache-Control"] = "private, no-store"
    return payload


@router.post("/segment")
async def gateway_segment_image(
    response: Response,
    file: UploadFile = File(..., description="JPEG, PNG, or WebP image"),
    bypass_cache: bool = Form(default=False),
    actor: User = Depends(get_current_user),
    cache: CacheManager = Depends(get_cache_manager),
    pool: VisionWorkerPool = Depends(get_vision_pool),
) -> dict[str, Any]:
    await _enforce_vision_rate_limit(actor.id, cache)
    raw_bytes, filename, content_type = await _read_bounded_image(file)
    payload, worker_url = await pool.forward_multipart_inference(
        path="/v1/segment",
        filename=filename,
        content_type=content_type,
        image_bytes=raw_bytes,
        form_fields={"bypass_cache": "true" if bypass_cache else "false"},
    )
    response.headers["X-CV-Worker"] = worker_url
    response.headers["Cache-Control"] = "private, no-store"
    return payload


@router.post("/depth")
async def gateway_estimate_depth(
    response: Response,
    file: UploadFile = File(..., description="JPEG, PNG, or WebP image"),
    include_preview_png: bool = Form(default=False),
    bypass_cache: bool = Form(default=False),
    actor: User = Depends(get_current_user),
    cache: CacheManager = Depends(get_cache_manager),
    pool: VisionWorkerPool = Depends(get_vision_pool),
) -> dict[str, Any]:
    await _enforce_vision_rate_limit(actor.id, cache)
    raw_bytes, filename, content_type = await _read_bounded_image(file)
    payload, worker_url = await pool.forward_multipart_inference(
        path="/v1/depth",
        filename=filename,
        content_type=content_type,
        image_bytes=raw_bytes,
        form_fields={
            "include_preview_png": "true" if include_preview_png else "false",
            "bypass_cache": "true" if bypass_cache else "false",
        },
    )
    response.headers["X-CV-Worker"] = worker_url
    response.headers["Cache-Control"] = "private, no-store"
    return payload


@router.get("/metrics")
async def get_vision_cluster_metrics(
    response: Response,
    _admin: User = Depends(require_admin),
    pool: VisionWorkerPool = Depends(get_vision_pool),
) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    return await pool.collect_cluster_metrics()
