"""3D Gaussian Splatting job orchestration service."""

import hashlib
import json
import uuid
from typing import Any

from fastapi import UploadFile

from app.clients.queue_client import JobQueuePublisherProtocol
from app.clients.s3_client import ObjectStorageAdapterProtocol
from app.config import settings
from app.core.archive_validator import read_and_validate_upload_zip
from app.core.exceptions import (
    AuthorizationError,
    ConflictError,
    NotFoundError,
    RateLimitExceededError,
    UpstreamUnavailableError,
)
from app.core.rate_limiter import UploadRateLimiter
from app.db.models.user import User, UserRole
from app.repositories.job_repo import ArtifactRecord, JobRecord, JobRepositoryProtocol
from app.schemas.jobs import (
    ArtifactMetadataResponse,
    ArtifactSignedDownloadItem,
    DeadLetterItemResponse,
    DurationStats,
    JobAssetDeliveryResponse,
    JobListResponse,
    JobResponse,
    ReconstructionMetricsResponse,
)

CPU_MOCK_JOB_WARNING = (
    "LOCAL CPU DEV MOCK OUTPUT: Generated synthetic Gaussian Splatting .ply/.splat "
    "artifacts without a CUDA GPU. Run workers-3dgs with Dockerfile.gpu for real splatfacto."
)


def _artifact_to_schema(a: ArtifactRecord) -> ArtifactMetadataResponse:
    return ArtifactMetadataResponse(
        id=a.id,
        artifact_type=a.artifact_type,  # type: ignore[arg-type]
        content_type=a.content_type,
        size_bytes=a.size_bytes,
        sha256=a.sha256,
        gaussian_count=a.gaussian_count,
        pipeline_engine=a.pipeline_engine,
        pipeline_version=a.pipeline_version,
        is_mock=a.is_mock,
        created_at=a.created_at,
    )


def job_record_to_response(rec: JobRecord, *, idempotent_replay: bool = False) -> JobResponse:
    return JobResponse(
        id=rec.id,
        owner_id=rec.owner_id,
        feature_id=rec.feature_id,
        name=rec.name,
        visibility=rec.visibility,  # type: ignore[arg-type]
        status=rec.status,  # type: ignore[arg-type]
        stage=rec.stage,
        progress_percent=rec.progress_percent,
        input_format=rec.input_format,
        image_count=rec.image_count,
        has_colmap_poses=rec.has_colmap_poses,
        source_size_bytes=rec.source_size_bytes,
        pipeline_engine=rec.pipeline_engine,
        pipeline_version=rec.pipeline_version,
        is_mock=rec.is_mock,
        attempt_count=rec.attempt_count,
        max_retries=rec.max_retries,
        timeout_seconds=rec.timeout_seconds,
        cancel_requested=rec.cancel_requested,
        error_code=rec.error_code,
        error_message=rec.error_message,
        params=rec.params,
        metrics=rec.metrics,
        artifacts=[_artifact_to_schema(a) for a in rec.artifacts],
        idempotent_replay=idempotent_replay,
        warning=CPU_MOCK_JOB_WARNING if rec.is_mock else None,
        queued_at=rec.queued_at,
        started_at=rec.started_at,
        completed_at=rec.completed_at,
        updated_at=rec.updated_at,
    )


class ReconstructionJobService:
    def __init__(
        self,
        *,
        repo: JobRepositoryProtocol,
        storage: ObjectStorageAdapterProtocol,
        queue: JobQueuePublisherProtocol,
        rate_limiter: UploadRateLimiter,
    ) -> None:
        self._repo = repo
        self._storage = storage
        self._queue = queue
        self._rate_limiter = rate_limiter

    async def submit_job(
        self,
        *,
        actor: User,
        name: str,
        visibility: str,
        feature_id: uuid.UUID | None,
        params: dict[str, Any],
        upload: UploadFile,
        idempotency_key: str | None,
    ) -> JobResponse:
        if visibility == "public" and actor.role not in (
            UserRole.EDITOR.value,
            UserRole.ADMIN.value,
        ):
            raise AuthorizationError(
                "Only 'editor' or 'admin' roles may create public 3D reconstruction assets."
            )

        raw_bytes, archive_meta = await read_and_validate_upload_zip(
            upload,
            max_upload_bytes=settings.upload_max_bytes,
            max_uncompressed_bytes=settings.archive_max_uncompressed_bytes,
            max_compression_ratio=settings.archive_max_compression_ratio,
            min_images=settings.archive_min_images,
            max_files=settings.archive_max_files,
        )

        req_fingerprint = hashlib.sha256(
            json.dumps(
                {
                    "name": name,
                    "visibility": visibility,
                    "feature_id": str(feature_id) if feature_id else None,
                    "params": params,
                    "source_sha256": archive_meta.sha256,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

        clean_idem = idempotency_key.strip() if idempotency_key else None
        if clean_idem:
            existing = await self._repo.get_by_idempotency_key(actor.id, clean_idem)
            if existing is not None:
                if existing.request_hash != req_fingerprint:
                    raise ConflictError(
                        "Idempotency-Key was already used with a different upload or parameters."
                    )
                return job_record_to_response(existing, idempotent_replay=True)

        active_count = await self._repo.count_active_for_user(actor.id)
        if active_count >= settings.max_concurrent_jobs_per_user:
            raise RateLimitExceededError(
                f"Maximum concurrent active 3DGS jobs ({settings.max_concurrent_jobs_per_user}) "
                "reached. Wait for running jobs to finish or cancel them.",
                retry_after_seconds=30,
            )

        await self._rate_limiter.check_and_increment(actor.id)

        job_id = uuid.uuid4()
        source_key = f"uploads/{actor.id}/{job_id}/source.zip"

        # Source captures are ALWAYS stored strictly private in S3/MinIO
        await self._storage.put_bytes(
            bucket=settings.s3_bucket_raw_imagery,
            key=source_key,
            data=raw_bytes,
            content_type="application/zip",
            metadata={
                "owner-id": str(actor.id),
                "job-id": str(job_id),
                "sha256": archive_meta.sha256,
            },
            is_public=False,
        )

        record = await self._repo.create(
            job_id=job_id,
            owner_id=actor.id,
            feature_id=feature_id,
            name=name,
            visibility=visibility,
            idempotency_key=clean_idem,
            request_hash=req_fingerprint,
            source_bucket=settings.s3_bucket_raw_imagery,
            source_key=source_key,
            source_size_bytes=archive_meta.size_bytes,
            source_sha256=archive_meta.sha256,
            image_count=archive_meta.image_count,
            has_colmap_poses=archive_meta.has_colmap_poses,
            max_retries=settings.job_default_max_retries,
            timeout_seconds=settings.job_default_timeout_seconds,
            params=params,
        )

        try:
            await self._queue.enqueue_job(job_id)
        except UpstreamUnavailableError as exc:
            await self._repo.mark_queue_failure(job_id, "queue_unavailable", exc.message)
            raise

        return job_record_to_response(record)

    async def get_job_authorized(self, job_id: uuid.UUID, viewer: User | None) -> JobRecord:
        rec = await self._repo.get_by_id(job_id)
        if rec is None:
            raise NotFoundError(f"Reconstruction job '{job_id}' was not found.")
        if rec.visibility == "private":
            if viewer is None or (
                rec.owner_id != viewer.id and viewer.role != UserRole.ADMIN.value
            ):
                raise NotFoundError(f"Reconstruction job '{job_id}' was not found.")
        return rec

    async def get_job(self, job_id: uuid.UUID, viewer: User | None) -> JobResponse:
        rec = await self.get_job_authorized(job_id, viewer)
        return job_record_to_response(rec)

    async def list_my_jobs(
        self,
        *,
        actor: User,
        status: str | None,
        limit: int,
        offset: int,
    ) -> JobListResponse:
        items, total = await self._repo.list_for_user(
            owner_id=actor.id, status=status, limit=limit, offset=offset
        )
        return JobListResponse(
            total=total,
            items=[job_record_to_response(r) for r in items],
        )

    async def cancel_job(self, job_id: uuid.UUID, actor: User) -> JobResponse:
        rec = await self._repo.get_by_id(job_id)
        if rec is None:
            raise NotFoundError(f"Reconstruction job '{job_id}' was not found.")
        if rec.owner_id != actor.id and actor.role != UserRole.ADMIN.value:
            raise NotFoundError(f"Reconstruction job '{job_id}' was not found.")

        updated = await self._repo.mark_cancelled_or_request_cancel(job_id)
        if updated is None:
            raise NotFoundError(f"Reconstruction job '{job_id}' was not found.")
        await self._queue.publish_cancel(job_id)
        return job_record_to_response(updated)

    async def get_signed_assets(
        self, job_id: uuid.UUID, viewer: User | None
    ) -> JobAssetDeliveryResponse:
        rec = await self.get_job_authorized(job_id, viewer)
        is_pub = rec.visibility == "public"
        signed_items: list[ArtifactSignedDownloadItem] = []

        for art in rec.artifacts:
            ext = (
                "ply"
                if art.artifact_type == "ply"
                else ("splat" if art.artifact_type == "splat" else "json")
            )
            filename = f"{rec.id}_{art.artifact_type}.{ext}"
            delivery = await self._storage.generate_delivery_url(
                bucket=art.bucket,
                key=art.object_key,
                filename=filename,
                sha256=art.sha256,
                is_public=is_pub,
            )
            signed_items.append(
                ArtifactSignedDownloadItem(
                    id=art.id,
                    artifact_type=art.artifact_type,  # type: ignore[arg-type]
                    content_type=art.content_type,
                    size_bytes=art.size_bytes,
                    sha256=art.sha256,
                    gaussian_count=art.gaussian_count,
                    pipeline_engine=art.pipeline_engine,
                    pipeline_version=art.pipeline_version,
                    is_mock=art.is_mock,
                    created_at=art.created_at,
                    download_url=delivery.url,
                    expires_in_seconds=delivery.expires_in_seconds,
                    cache_control=delivery.cache_control,
                    delivery_mode=delivery.delivery_mode,
                )
            )

        return JobAssetDeliveryResponse(
            job_id=rec.id,
            visibility=rec.visibility,  # type: ignore[arg-type]
            pipeline_engine=rec.pipeline_engine,
            pipeline_version=rec.pipeline_version,
            is_mock=rec.is_mock,
            warning=CPU_MOCK_JOB_WARNING if rec.is_mock else None,
            assets=signed_items,
        )

    async def list_dlq(self, *, unreviewed_only: bool) -> list[DeadLetterItemResponse]:
        rows = await self._repo.list_dead_letters(unreviewed_only=unreviewed_only)
        return [
            DeadLetterItemResponse(
                id=r.id,
                job_id=r.job_id,
                owner_id=r.owner_id,
                attempt_count=r.attempt_count,
                error_code=r.error_code,
                error_message=r.error_message,
                payload_snapshot=r.payload_snapshot,
                failed_at=r.failed_at,
                reviewed_at=r.reviewed_at,
                reviewed_by=r.reviewed_by,
                resolution_notes=r.resolution_notes,
            )
            for r in rows
        ]

    async def admin_retry_dead_letter(
        self,
        *,
        job_id: uuid.UUID,
        admin: User,
        resolution_notes: str,
    ) -> JobResponse:
        updated = await self._repo.requeue_from_dead_letter(
            job_id=job_id,
            admin_id=admin.id,
            resolution_notes=resolution_notes,
        )
        if updated is None:
            raise NotFoundError(f"Reconstruction job '{job_id}' was not found.")
        await self._queue.enqueue_job(job_id, retry_seq=updated.attempt_count + 1)
        return job_record_to_response(updated)

    async def collect_metrics(self) -> ReconstructionMetricsResponse:
        db_snap = await self._repo.get_metrics_snapshot()
        queue_depth = await self._queue.get_queue_depth()
        workers_gpu = await self._queue.get_worker_heartbeats()
        return ReconstructionMetricsResponse(
            queue_depth=queue_depth,
            jobs_by_status=db_snap["jobs_by_status"],
            dlq_unreviewed_count=db_snap["dlq_unreviewed_count"],
            duration_seconds=DurationStats(**db_snap["duration_seconds"]),
            workers_gpu=workers_gpu,
        )
