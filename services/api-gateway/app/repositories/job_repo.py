"""PostgreSQL repository for 3DGS jobs, artifacts, dead-letter queue, and duration metrics."""

import math
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import ConflictError
from app.db.models.reconstruction import (
    TERMINAL_JOB_STATUSES,
    JobStatus,
    ReconstructionArtifact,
    ReconstructionDeadLetter,
    ReconstructionJob,
)


@dataclass
class ArtifactRecord:
    id: uuid.UUID
    job_id: uuid.UUID
    artifact_type: str
    bucket: str
    object_key: str
    content_type: str
    size_bytes: int
    sha256: str
    gaussian_count: int | None
    pipeline_engine: str
    pipeline_version: str
    is_mock: bool
    created_at: datetime


@dataclass
class JobRecord:
    id: uuid.UUID
    owner_id: uuid.UUID
    feature_id: uuid.UUID | None
    name: str
    visibility: str
    status: str
    stage: str
    progress_percent: int
    idempotency_key: str | None
    request_hash: str
    input_format: str
    source_bucket: str
    source_key: str
    source_size_bytes: int
    source_sha256: str
    image_count: int
    has_colmap_poses: bool
    pipeline_engine: str
    pipeline_version: str
    is_mock: bool
    attempt_count: int
    max_retries: int
    timeout_seconds: int
    cancel_requested: bool
    error_code: str | None
    error_message: str | None
    params: dict[str, Any]
    metrics: dict[str, Any]
    queued_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    updated_at: datetime
    artifacts: list[ArtifactRecord] = field(default_factory=list)


@dataclass
class DeadLetterRecord:
    id: uuid.UUID
    job_id: uuid.UUID
    owner_id: uuid.UUID
    attempt_count: int
    error_code: str
    error_message: str
    payload_snapshot: dict[str, Any]
    failed_at: datetime
    reviewed_at: datetime | None
    reviewed_by: uuid.UUID | None
    resolution_notes: str | None


def _artifact_to_rec(a: ReconstructionArtifact) -> ArtifactRecord:
    return ArtifactRecord(
        id=a.id,
        job_id=a.job_id,
        artifact_type=a.artifact_type,
        bucket=a.bucket,
        object_key=a.object_key,
        content_type=a.content_type,
        size_bytes=a.size_bytes,
        sha256=a.sha256,
        gaussian_count=a.gaussian_count,
        pipeline_engine=a.pipeline_engine,
        pipeline_version=a.pipeline_version,
        is_mock=a.is_mock,
        created_at=a.created_at,
    )


def _job_to_rec(j: ReconstructionJob, artifacts: list[ReconstructionArtifact]) -> JobRecord:
    return JobRecord(
        id=j.id,
        owner_id=j.owner_id,
        feature_id=j.feature_id,
        name=j.name,
        visibility=j.visibility,
        status=j.status,
        stage=j.stage,
        progress_percent=j.progress_percent,
        idempotency_key=j.idempotency_key,
        request_hash=j.request_hash,
        input_format=j.input_format,
        source_bucket=j.source_bucket,
        source_key=j.source_key,
        source_size_bytes=j.source_size_bytes,
        source_sha256=j.source_sha256,
        image_count=j.image_count,
        has_colmap_poses=j.has_colmap_poses,
        pipeline_engine=j.pipeline_engine,
        pipeline_version=j.pipeline_version,
        is_mock=j.is_mock,
        attempt_count=j.attempt_count,
        max_retries=j.max_retries,
        timeout_seconds=j.timeout_seconds,
        cancel_requested=j.cancel_requested,
        error_code=j.error_code,
        error_message=j.error_message,
        params=dict(j.params or {}),
        metrics=dict(j.metrics or {}),
        queued_at=j.queued_at,
        started_at=j.started_at,
        completed_at=j.completed_at,
        updated_at=j.updated_at,
        artifacts=[_artifact_to_rec(a) for a in artifacts],
    )


class JobRepositoryProtocol(Protocol):
    async def get_by_id(self, job_id: uuid.UUID) -> JobRecord | None: ...
    async def get_by_idempotency_key(
        self, owner_id: uuid.UUID, idempotency_key: str
    ) -> JobRecord | None: ...
    async def count_active_for_user(self, owner_id: uuid.UUID) -> int: ...
    async def create(
        self,
        *,
        job_id: uuid.UUID,
        owner_id: uuid.UUID,
        feature_id: uuid.UUID | None,
        name: str,
        visibility: str,
        idempotency_key: str | None,
        request_hash: str,
        source_bucket: str,
        source_key: str,
        source_size_bytes: int,
        source_sha256: str,
        image_count: int,
        has_colmap_poses: bool,
        max_retries: int,
        timeout_seconds: int,
        params: dict[str, Any],
    ) -> JobRecord: ...
    async def list_for_user(
        self,
        *,
        owner_id: uuid.UUID,
        status: str | None,
        limit: int,
        offset: int,
    ) -> tuple[list[JobRecord], int]: ...
    async def mark_cancelled_or_request_cancel(self, job_id: uuid.UUID) -> JobRecord | None: ...
    async def mark_queue_failure(
        self, job_id: uuid.UUID, error_code: str, error_message: str
    ) -> None: ...
    async def list_dead_letters(
        self, *, unreviewed_only: bool = False
    ) -> list[DeadLetterRecord]: ...
    async def requeue_from_dead_letter(
        self,
        *,
        job_id: uuid.UUID,
        admin_id: uuid.UUID,
        resolution_notes: str,
    ) -> JobRecord | None: ...
    async def get_metrics_snapshot(self) -> dict[str, Any]: ...


class SqlAlchemyJobRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def _load_artifacts(self, job_id: uuid.UUID) -> list[ReconstructionArtifact]:
        res = await self._session.execute(
            select(ReconstructionArtifact)
            .where(ReconstructionArtifact.job_id == job_id)
            .order_by(ReconstructionArtifact.created_at.asc())
        )
        return list(res.scalars().all())

    async def get_by_id(self, job_id: uuid.UUID) -> JobRecord | None:
        res = await self._session.execute(
            select(ReconstructionJob).where(ReconstructionJob.id == job_id)
        )
        job = res.scalar_one_or_none()
        if job is None:
            return None
        arts = await self._load_artifacts(job.id)
        return _job_to_rec(job, arts)

    async def get_by_idempotency_key(
        self, owner_id: uuid.UUID, idempotency_key: str
    ) -> JobRecord | None:
        res = await self._session.execute(
            select(ReconstructionJob).where(
                ReconstructionJob.owner_id == owner_id,
                ReconstructionJob.idempotency_key == idempotency_key,
            )
        )
        job = res.scalar_one_or_none()
        if job is None:
            return None
        arts = await self._load_artifacts(job.id)
        return _job_to_rec(job, arts)

    async def count_active_for_user(self, owner_id: uuid.UUID) -> int:
        res = await self._session.execute(
            select(func.count())
            .select_from(ReconstructionJob)
            .where(
                ReconstructionJob.owner_id == owner_id,
                ReconstructionJob.status.in_([JobStatus.QUEUED.value, JobStatus.RUNNING.value]),
            )
        )
        return int(res.scalar_one())

    async def create(
        self,
        *,
        job_id: uuid.UUID,
        owner_id: uuid.UUID,
        feature_id: uuid.UUID | None,
        name: str,
        visibility: str,
        idempotency_key: str | None,
        request_hash: str,
        source_bucket: str,
        source_key: str,
        source_size_bytes: int,
        source_sha256: str,
        image_count: int,
        has_colmap_poses: bool,
        max_retries: int,
        timeout_seconds: int,
        params: dict[str, Any],
    ) -> JobRecord:
        now = datetime.now(UTC)
        entity = ReconstructionJob(
            id=job_id,
            owner_id=owner_id,
            feature_id=feature_id,
            name=name,
            visibility=visibility,
            status=JobStatus.QUEUED.value,
            stage="queued",
            progress_percent=0,
            idempotency_key=idempotency_key,
            request_hash=request_hash,
            input_format="images_zip",
            source_bucket=source_bucket,
            source_key=source_key,
            source_size_bytes=source_size_bytes,
            source_sha256=source_sha256,
            image_count=image_count,
            has_colmap_poses=has_colmap_poses,
            pipeline_engine="nerfstudio-splatfacto",
            pipeline_version="pending",
            is_mock=False,
            attempt_count=0,
            max_retries=max_retries,
            timeout_seconds=timeout_seconds,
            cancel_requested=False,
            params=params,
            metrics={},
            queued_at=now,
            updated_at=now,
        )
        self._session.add(entity)
        try:
            await self._session.commit()
        except IntegrityError as exc:
            await self._session.rollback()
            raise ConflictError("Duplicate idempotency key for concurrent job creation.") from exc
        await self._session.refresh(entity)
        return _job_to_rec(entity, [])

    async def list_for_user(
        self,
        *,
        owner_id: uuid.UUID,
        status: str | None,
        limit: int,
        offset: int,
    ) -> tuple[list[JobRecord], int]:
        conds = [ReconstructionJob.owner_id == owner_id]
        if status:
            conds.append(ReconstructionJob.status == status)

        total = int(
            (
                await self._session.execute(
                    select(func.count()).select_from(ReconstructionJob).where(*conds)
                )
            ).scalar_one()
        )
        rows = (
            (
                await self._session.execute(
                    select(ReconstructionJob)
                    .where(*conds)
                    .order_by(ReconstructionJob.queued_at.desc())
                    .limit(limit)
                    .offset(offset)
                )
            )
            .scalars()
            .all()
        )
        items: list[JobRecord] = []
        for r in rows:
            arts = await self._load_artifacts(r.id)
            items.append(_job_to_rec(r, arts))
        return items, total

    async def mark_cancelled_or_request_cancel(self, job_id: uuid.UUID) -> JobRecord | None:
        res = await self._session.execute(
            select(ReconstructionJob).where(ReconstructionJob.id == job_id)
        )
        job = res.scalar_one_or_none()
        if job is None:
            return None
        if job.status in TERMINAL_JOB_STATUSES:
            raise ConflictError(f"Job '{job_id}' is already in terminal state '{job.status}'.")

        now = datetime.now(UTC)
        job.cancel_requested = True
        if job.status == JobStatus.QUEUED.value:
            job.status = JobStatus.CANCELLED.value
            job.stage = "cancelled"
            job.completed_at = now
        else:
            job.stage = "cancelling"
        job.updated_at = now
        await self._session.commit()
        await self._session.refresh(job)
        arts = await self._load_artifacts(job.id)
        return _job_to_rec(job, arts)

    async def mark_queue_failure(
        self, job_id: uuid.UUID, error_code: str, error_message: str
    ) -> None:
        res = await self._session.execute(
            select(ReconstructionJob).where(ReconstructionJob.id == job_id)
        )
        job = res.scalar_one_or_none()
        if job is None:
            return
        now = datetime.now(UTC)
        job.status = JobStatus.FAILED.value
        job.stage = "enqueue_failed"
        job.error_code = error_code
        job.error_message = error_message
        job.completed_at = now
        job.updated_at = now
        await self._session.commit()

    async def list_dead_letters(self, *, unreviewed_only: bool = False) -> list[DeadLetterRecord]:
        stmt = select(ReconstructionDeadLetter).order_by(ReconstructionDeadLetter.failed_at.desc())
        if unreviewed_only:
            stmt = stmt.where(ReconstructionDeadLetter.reviewed_at.is_(None))
        rows = (await self._session.execute(stmt)).scalars().all()
        return [
            DeadLetterRecord(
                id=r.id,
                job_id=r.job_id,
                owner_id=r.owner_id,
                attempt_count=r.attempt_count,
                error_code=r.error_code,
                error_message=r.error_message,
                payload_snapshot=dict(r.payload_snapshot or {}),
                failed_at=r.failed_at,
                reviewed_at=r.reviewed_at,
                reviewed_by=r.reviewed_by,
                resolution_notes=r.resolution_notes,
            )
            for r in rows
        ]

    async def requeue_from_dead_letter(
        self,
        *,
        job_id: uuid.UUID,
        admin_id: uuid.UUID,
        resolution_notes: str,
    ) -> JobRecord | None:
        res = await self._session.execute(
            select(ReconstructionJob).where(ReconstructionJob.id == job_id)
        )
        job = res.scalar_one_or_none()
        if job is None:
            return None
        if job.status != JobStatus.FAILED.value:
            raise ConflictError(f"Only failed jobs can be re-queued (current: '{job.status}').")

        now = datetime.now(UTC)
        dlq_res = await self._session.execute(
            select(ReconstructionDeadLetter).where(ReconstructionDeadLetter.job_id == job_id)
        )
        dlq = dlq_res.scalar_one_or_none()
        if dlq is not None:
            dlq.reviewed_at = now
            dlq.reviewed_by = admin_id
            dlq.resolution_notes = resolution_notes

        job.status = JobStatus.QUEUED.value
        job.stage = "requeued_by_admin"
        job.progress_percent = 0
        job.error_code = None
        job.error_message = None
        job.cancel_requested = False
        job.completed_at = None
        job.updated_at = now
        await self._session.commit()
        await self._session.refresh(job)
        arts = await self._load_artifacts(job.id)
        return _job_to_rec(job, arts)

    async def get_metrics_snapshot(self) -> dict[str, Any]:
        status_rows = (
            await self._session.execute(
                select(ReconstructionJob.status, func.count()).group_by(ReconstructionJob.status)
            )
        ).all()
        counts = {st.value: 0 for st in JobStatus}
        for st_name, cnt in status_rows:
            counts[str(st_name)] = int(cnt)

        dlq_unreviewed = int(
            (
                await self._session.execute(
                    select(func.count())
                    .select_from(ReconstructionDeadLetter)
                    .where(ReconstructionDeadLetter.reviewed_at.is_(None))
                )
            ).scalar_one()
        )

        completed_rows = (
            await self._session.execute(
                select(ReconstructionJob.started_at, ReconstructionJob.completed_at).where(
                    ReconstructionJob.started_at.is_not(None),
                    ReconstructionJob.completed_at.is_not(None),
                )
            )
        ).all()
        durations = sorted(
            max(0.0, (comp - start).total_seconds())
            for start, comp in completed_rows
            if start is not None and comp is not None
        )
        if durations:
            avg_s = round(sum(durations) / len(durations), 3)
            p95_idx = min(len(durations) - 1, max(0, math.ceil(0.95 * len(durations)) - 1))
            p95_s = round(durations[p95_idx], 3)
            max_s = round(durations[-1], 3)
        else:
            avg_s = p95_s = max_s = 0.0

        return {
            "jobs_by_status": counts,
            "dlq_unreviewed_count": dlq_unreviewed,
            "duration_seconds": {
                "completed_jobs": len(durations),
                "avg_seconds": avg_s,
                "p95_seconds": p95_s,
                "max_seconds": max_s,
            },
        }
