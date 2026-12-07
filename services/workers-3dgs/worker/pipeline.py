"""Orchestrates 3DGS job execution, progress Pub/Sub, timeouts, retries, cancel, and DLQ."""

import asyncio
import hashlib
import json
import logging
import time
import uuid
from datetime import UTC, datetime
from typing import Any

from arq import Retry
from redis.asyncio import Redis

from worker.config import settings
from worker.db import ClaimedJob, PersistedArtifactSpec, WorkerJobStoreProtocol
from worker.engines import (
    JobCancelledInterrupt,
    NonRetryableReconstructionError,
    ReconstructionEngineProtocol,
    TransientReconstructionError,
)
from worker.storage import WorkerStorageProtocol
from worker.telemetry import publish_worker_heartbeat

logger = logging.getLogger(__name__)


class ReconstructionWorkerPipeline:
    def __init__(
        self,
        *,
        job_store: WorkerJobStoreProtocol,
        storage: WorkerStorageProtocol,
        engine: ReconstructionEngineProtocol,
        pubsub_redis: Redis,
    ) -> None:
        self._store = job_store
        self._storage = storage
        self._engine = engine
        self._redis = pubsub_redis

    async def _emit_ws_event(
        self,
        *,
        event_kind: str,
        job_id: uuid.UUID,
        status: str,
        stage: str,
        progress_percent: int,
        attempt_count: int,
        pipeline_engine: str = "nerfstudio-splatfacto",
        pipeline_version: str = "pending",
        is_mock: bool = False,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> None:
        payload = {
            "event": event_kind,
            "job_id": str(job_id),
            "status": status,
            "stage": stage,
            "progress_percent": progress_percent,
            "attempt_count": attempt_count,
            "pipeline_engine": pipeline_engine,
            "pipeline_version": pipeline_version,
            "is_mock": is_mock,
            "error_code": error_code,
            "error_message": error_message,
            "updated_at": datetime.now(UTC).isoformat(),
        }
        try:
            await self._redis.publish(f"geo:jobs:progress:{job_id}", json.dumps(payload))
        except Exception as exc:
            logger.warning("Redis Pub/Sub progress publish failed for '%s': %s", job_id, exc)

    async def execute_job(self, job_id: uuid.UUID) -> dict[str, Any]:
        claimed = await self._store.claim_job(job_id)
        if claimed is None:
            logger.info("Job '%s' already claimed, cancelled, or not in queued state.", job_id)
            return {"status": "skipped", "job_id": str(job_id)}

        await publish_worker_heartbeat(self._redis, active_job_id=str(job_id))
        cancel_flag = asyncio.Event()
        start_mono = time.monotonic()

        async def _watch_cancel_channel() -> None:
            pubsub = self._redis.pubsub()
            channel = f"geo:jobs:control:{job_id}"
            try:
                await pubsub.subscribe(channel)
                while not cancel_flag.is_set():
                    msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=0.5)
                    if msg and msg.get("data"):
                        cancel_flag.set()
                        return
                    await asyncio.sleep(0.05)
            except Exception:
                return
            finally:
                try:
                    await pubsub.unsubscribe(channel)
                    await pubsub.aclose()
                except Exception:
                    pass

        watcher_task = asyncio.create_task(_watch_cancel_channel())

        async def should_cancel() -> bool:
            if cancel_flag.is_set():
                return True
            if await self._store.is_cancel_requested(job_id):
                cancel_flag.set()
                return True
            return False

        async def on_progress(stage: str, pct: int) -> None:
            await self._store.update_progress(job_id, stage=stage, progress_percent=pct)
            await self._emit_ws_event(
                event_kind="progress",
                job_id=job_id,
                status="running",
                stage=stage,
                progress_percent=pct,
                attempt_count=claimed.attempt_count,
            )

        try:
            result = await asyncio.wait_for(
                self._run_locked_execution(
                    claimed=claimed,
                    on_progress=on_progress,
                    should_cancel=should_cancel,
                    start_mono=start_mono,
                ),
                timeout=float(claimed.timeout_seconds),
            )
            return result
        except JobCancelledInterrupt:
            await self._store.mark_cancelled(job_id)
            await self._emit_ws_event(
                event_kind="terminal",
                job_id=job_id,
                status="cancelled",
                stage="cancelled",
                progress_percent=0,
                attempt_count=claimed.attempt_count,
            )
            return {"status": "cancelled", "job_id": str(job_id)}
        except TimeoutError as exc:
            return await self._handle_failure(
                claimed=claimed,
                error_code="job_timeout",
                error_message=f"Job exceeded wall-clock timeout of {claimed.timeout_seconds}s.",
                retryable=True,
                cause=exc,
            )
        except TransientReconstructionError as exc:
            return await self._handle_failure(
                claimed=claimed,
                error_code=exc.code,
                error_message=str(exc),
                retryable=True,
                cause=exc,
            )
        except NonRetryableReconstructionError as exc:
            return await self._handle_failure(
                claimed=claimed,
                error_code=exc.code,
                error_message=str(exc),
                retryable=False,
                cause=exc,
            )
        except Exception as exc:
            logger.exception("Unexpected error processing 3DGS job '%s'", job_id)
            return await self._handle_failure(
                claimed=claimed,
                error_code="worker_unexpected_error",
                error_message=str(exc) or type(exc).__name__,
                retryable=True,
                cause=exc,
            )
        finally:
            cancel_flag.set()
            watcher_task.cancel()
            await asyncio.gather(watcher_task, return_exceptions=True)
            await publish_worker_heartbeat(self._redis, active_job_id=None)

    async def _run_locked_execution(
        self,
        *,
        claimed: ClaimedJob,
        on_progress: Any,
        should_cancel: Any,
        start_mono: float,
    ) -> dict[str, Any]:
        await on_progress("downloading_source", 5)
        try:
            archive_bytes = await self._storage.get_bytes(
                bucket=claimed.source_bucket, key=claimed.source_key
            )
        except Exception as exc:
            raise TransientReconstructionError(
                f"Failed to download source object '{claimed.source_key}': {exc}",
                code="storage_download_failed",
            ) from exc

        if await should_cancel():
            raise JobCancelledInterrupt("Cancelled after downloading source archive.")

        recon_res = await self._engine.reconstruct(
            job_id=str(claimed.id),
            archive_bytes=archive_bytes,
            has_colmap_poses=claimed.has_colmap_poses,
            params=claimed.params,
            on_progress=on_progress,
            should_cancel=should_cancel,
        )

        if await should_cancel():
            raise JobCancelledInterrupt("Cancelled prior to uploading output artifacts.")

        await on_progress("uploading_3dgs_assets", 95)
        is_pub = claimed.visibility == "public"
        prefix = f"public/{claimed.id}" if is_pub else f"private/{claimed.owner_id}/{claimed.id}"

        persisted_specs: list[PersistedArtifactSpec] = []
        for art in recon_res.artifacts:
            sha = hashlib.sha256(art.data).hexdigest()
            ext = (
                "ply"
                if art.artifact_type == "ply"
                else ("splat" if art.artifact_type == "splat" else "json")
            )
            obj_key = f"{prefix}/scene_{sha[:12]}.{ext}"
            try:
                await self._storage.put_bytes(
                    bucket=settings.s3_bucket_3dgs_assets,
                    key=obj_key,
                    data=art.data,
                    content_type=art.content_type,
                    metadata={
                        "job-id": str(claimed.id),
                        "pipeline-engine": recon_res.pipeline_engine,
                        "pipeline-version": recon_res.pipeline_version,
                        "is-mock": str(recon_res.is_mock).lower(),
                        "sha256": sha,
                    },
                    is_public=is_pub,
                )
            except Exception as exc:
                raise TransientReconstructionError(
                    f"Failed uploading artifact '{art.artifact_type}': {exc}",
                    code="storage_upload_failed",
                ) from exc

            persisted_specs.append(
                PersistedArtifactSpec(
                    artifact_type=art.artifact_type,
                    bucket=settings.s3_bucket_3dgs_assets,
                    object_key=obj_key,
                    content_type=art.content_type,
                    size_bytes=len(art.data),
                    sha256=sha,
                    gaussian_count=art.gaussian_count,
                    pipeline_engine=recon_res.pipeline_engine,
                    pipeline_version=recon_res.pipeline_version,
                    is_mock=recon_res.is_mock,
                )
            )

        elapsed = round(time.monotonic() - start_mono, 3)
        final_metrics = {**recon_res.metrics, "duration_seconds": elapsed}

        await self._store.complete_succeeded(
            claimed.id,
            pipeline_engine=recon_res.pipeline_engine,
            pipeline_version=recon_res.pipeline_version,
            is_mock=recon_res.is_mock,
            metrics=final_metrics,
            artifacts=persisted_specs,
        )
        await self._emit_ws_event(
            event_kind="terminal",
            job_id=claimed.id,
            status="succeeded",
            stage="completed",
            progress_percent=100,
            attempt_count=claimed.attempt_count,
            pipeline_engine=recon_res.pipeline_engine,
            pipeline_version=recon_res.pipeline_version,
            is_mock=recon_res.is_mock,
        )
        return {
            "status": "succeeded",
            "job_id": str(claimed.id),
            "is_mock": recon_res.is_mock,
            "gaussian_count": recon_res.gaussian_count,
        }

    async def _handle_failure(
        self,
        *,
        claimed: ClaimedJob,
        error_code: str,
        error_message: str,
        retryable: bool,
        cause: BaseException,
    ) -> dict[str, Any]:
        # attempt_count starts at 1 on initial run; allow `max_retries` additional attempts
        if retryable and claimed.attempt_count <= claimed.max_retries:
            await self._store.mark_retry_queued(
                claimed.id, error_code=error_code, error_message=error_message
            )
            await self._emit_ws_event(
                event_kind="progress",
                job_id=claimed.id,
                status="queued",
                stage="retry_scheduled",
                progress_percent=0,
                attempt_count=claimed.attempt_count,
                error_code=error_code,
                error_message=error_message,
            )
            backoff_seconds = min(60, 5 * claimed.attempt_count)
            raise Retry(defer=backoff_seconds) from cause

        snapshot = {
            "job_id": str(claimed.id),
            "source_bucket": claimed.source_bucket,
            "source_key": claimed.source_key,
            "attempt_count": claimed.attempt_count,
            "max_retries": claimed.max_retries,
            "params": claimed.params,
            "worker_id": settings.worker_id,
        }
        await self._store.mark_failed_and_dead_letter(
            claimed.id,
            owner_id=claimed.owner_id,
            attempt_count=claimed.attempt_count,
            error_code=error_code,
            error_message=error_message,
            payload_snapshot=snapshot,
        )
        try:
            await self._redis.lpush(
                "geo:3dgs:dlq", json.dumps({**snapshot, "error_code": error_code})
            )
        except Exception:
            pass

        await self._emit_ws_event(
            event_kind="terminal",
            job_id=claimed.id,
            status="failed",
            stage="failed",
            progress_percent=0,
            attempt_count=claimed.attempt_count,
            error_code=error_code,
            error_message=error_message,
        )
        return {
            "status": "failed",
            "job_id": str(claimed.id),
            "error_code": error_code,
        }
