"""PostgreSQL persistence adapter for 3DGS worker job state transitions, artifacts, and DLQ."""

import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine

from worker.config import settings


@dataclass
class ClaimedJob:
    id: uuid.UUID
    owner_id: uuid.UUID
    visibility: str
    source_bucket: str
    source_key: str
    has_colmap_poses: bool
    attempt_count: int
    max_retries: int
    timeout_seconds: int
    cancel_requested: bool
    params: dict[str, Any]


@dataclass(frozen=True)
class PersistedArtifactSpec:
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


class WorkerJobStoreProtocol(Protocol):
    async def claim_job(self, job_id: uuid.UUID) -> ClaimedJob | None: ...
    async def is_cancel_requested(self, job_id: uuid.UUID) -> bool: ...
    async def update_progress(
        self, job_id: uuid.UUID, *, stage: str, progress_percent: int
    ) -> None: ...
    async def complete_succeeded(
        self,
        job_id: uuid.UUID,
        *,
        pipeline_engine: str,
        pipeline_version: str,
        is_mock: bool,
        metrics: dict[str, Any],
        artifacts: list[PersistedArtifactSpec],
    ) -> None: ...
    async def mark_cancelled(self, job_id: uuid.UUID) -> None: ...
    async def mark_retry_queued(
        self, job_id: uuid.UUID, *, error_code: str, error_message: str
    ) -> None: ...
    async def mark_failed_and_dead_letter(
        self,
        job_id: uuid.UUID,
        *,
        owner_id: uuid.UUID,
        attempt_count: int,
        error_code: str,
        error_message: str,
        payload_snapshot: dict[str, Any],
    ) -> None: ...


class SqlAlchemyWorkerJobStore:
    def __init__(self, database_url: str | None = None) -> None:
        self._engine: AsyncEngine = create_async_engine(
            database_url or settings.database_url,
            pool_size=5,
            max_overflow=5,
            pool_pre_ping=True,
        )
        self._sessions = async_sessionmaker(self._engine, expire_on_commit=False)

    async def close(self) -> None:
        await self._engine.dispose()

    async def claim_job(self, job_id: uuid.UUID) -> ClaimedJob | None:
        now = datetime.now(UTC)
        async with self._sessions() as session:
            row = (
                (
                    await session.execute(
                        text(
                            """
                        UPDATE reconstruction_jobs
                        SET status = 'running',
                            stage = 'initializing',
                            attempt_count = attempt_count + 1,
                            started_at = COALESCE(started_at, :now),
                            updated_at = :now
                        WHERE id = :jid
                          AND status = 'queued'
                          AND cancel_requested = false
                        RETURNING id, owner_id, visibility, source_bucket, source_key,
                                  has_colmap_poses, attempt_count, max_retries,
                                  timeout_seconds, cancel_requested, params
                        """
                        ),
                        {"jid": job_id, "now": now},
                    )
                )
                .mappings()
                .first()
            )
            await session.commit()
            if row is None:
                return None

            raw_params = row["params"]
            parsed_params = (
                json.loads(raw_params) if isinstance(raw_params, str) else dict(raw_params or {})
            )
            return ClaimedJob(
                id=row["id"],
                owner_id=row["owner_id"],
                visibility=str(row["visibility"]),
                source_bucket=str(row["source_bucket"]),
                source_key=str(row["source_key"]),
                has_colmap_poses=bool(row["has_colmap_poses"]),
                attempt_count=int(row["attempt_count"]),
                max_retries=int(row["max_retries"]),
                timeout_seconds=int(row["timeout_seconds"]),
                cancel_requested=bool(row["cancel_requested"]),
                params=parsed_params,
            )

    async def is_cancel_requested(self, job_id: uuid.UUID) -> bool:
        async with self._sessions() as session:
            val = (
                await session.execute(
                    text(
                        "SELECT cancel_requested OR status = 'cancelled' "
                        "FROM reconstruction_jobs WHERE id = :jid"
                    ),
                    {"jid": job_id},
                )
            ).scalar_one_or_none()
            return bool(val)

    async def update_progress(
        self, job_id: uuid.UUID, *, stage: str, progress_percent: int
    ) -> None:
        async with self._sessions() as session:
            await session.execute(
                text(
                    """
                    UPDATE reconstruction_jobs
                    SET stage = :stage,
                        progress_percent = :pct,
                        updated_at = :now
                    WHERE id = :jid AND status = 'running'
                    """
                ),
                {
                    "jid": job_id,
                    "stage": stage,
                    "pct": max(0, min(100, progress_percent)),
                    "now": datetime.now(UTC),
                },
            )
            await session.commit()

    async def complete_succeeded(
        self,
        job_id: uuid.UUID,
        *,
        pipeline_engine: str,
        pipeline_version: str,
        is_mock: bool,
        metrics: dict[str, Any],
        artifacts: list[PersistedArtifactSpec],
    ) -> None:
        now = datetime.now(UTC)
        async with self._sessions() as session:
            for art in artifacts:
                await session.execute(
                    text(
                        """
                        INSERT INTO reconstruction_artifacts (
                            id, job_id, artifact_type, bucket, object_key, content_type,
                            size_bytes, sha256, gaussian_count, pipeline_engine,
                            pipeline_version, is_mock, created_at
                        ) VALUES (
                            :id, :job_id, :atype, :bucket, :okey, :ctype,
                            :sbytes, :sha, :gcount, :pengine,
                            :pver, :ismock, :now
                        )
                        """
                    ),
                    {
                        "id": uuid.uuid4(),
                        "job_id": job_id,
                        "atype": art.artifact_type,
                        "bucket": art.bucket,
                        "okey": art.object_key,
                        "ctype": art.content_type,
                        "sbytes": art.size_bytes,
                        "sha": art.sha256,
                        "gcount": art.gaussian_count,
                        "pengine": art.pipeline_engine,
                        "pver": art.pipeline_version,
                        "ismock": art.is_mock,
                        "now": now,
                    },
                )

            await session.execute(
                text(
                    """
                    UPDATE reconstruction_jobs
                    SET status = 'succeeded',
                        stage = 'completed',
                        progress_percent = 100,
                        pipeline_engine = :pengine,
                        pipeline_version = :pver,
                        is_mock = :ismock,
                        metrics = CAST(:metrics AS jsonb),
                        error_code = NULL,
                        error_message = NULL,
                        completed_at = :now,
                        updated_at = :now
                    WHERE id = :jid
                    """
                ),
                {
                    "jid": job_id,
                    "pengine": pipeline_engine,
                    "pver": pipeline_version,
                    "ismock": is_mock,
                    "metrics": json.dumps(metrics),
                    "now": now,
                },
            )
            await session.commit()

    async def mark_cancelled(self, job_id: uuid.UUID) -> None:
        now = datetime.now(UTC)
        async with self._sessions() as session:
            await session.execute(
                text(
                    """
                    UPDATE reconstruction_jobs
                    SET status = 'cancelled',
                        stage = 'cancelled',
                        cancel_requested = true,
                        completed_at = :now,
                        updated_at = :now
                    WHERE id = :jid
                    """
                ),
                {"jid": job_id, "now": now},
            )
            await session.commit()

    async def mark_retry_queued(
        self, job_id: uuid.UUID, *, error_code: str, error_message: str
    ) -> None:
        now = datetime.now(UTC)
        async with self._sessions() as session:
            await session.execute(
                text(
                    """
                    UPDATE reconstruction_jobs
                    SET status = 'queued',
                        stage = 'retry_scheduled',
                        error_code = :ecode,
                        error_message = :emsg,
                        updated_at = :now
                    WHERE id = :jid
                    """
                ),
                {
                    "jid": job_id,
                    "ecode": error_code,
                    "emsg": error_message[:1000],
                    "now": now,
                },
            )
            await session.commit()

    async def mark_failed_and_dead_letter(
        self,
        job_id: uuid.UUID,
        *,
        owner_id: uuid.UUID,
        attempt_count: int,
        error_code: str,
        error_message: str,
        payload_snapshot: dict[str, Any],
    ) -> None:
        now = datetime.now(UTC)
        async with self._sessions() as session:
            await session.execute(
                text(
                    """
                    UPDATE reconstruction_jobs
                    SET status = 'failed',
                        stage = 'failed',
                        error_code = :ecode,
                        error_message = :emsg,
                        completed_at = :now,
                        updated_at = :now
                    WHERE id = :jid
                    """
                ),
                {
                    "jid": job_id,
                    "ecode": error_code,
                    "emsg": error_message[:2000],
                    "now": now,
                },
            )
            await session.execute(
                text(
                    """
                    INSERT INTO reconstruction_dead_letters (
                        id, job_id, owner_id, attempt_count, error_code,
                        error_message, payload_snapshot, failed_at
                    ) VALUES (
                        :id, :jid, :oid, :att, :ecode,
                        :emsg, CAST(:snap AS jsonb), :now
                    )
                    ON CONFLICT (job_id) DO UPDATE
                    SET attempt_count = EXCLUDED.attempt_count,
                        error_code = EXCLUDED.error_code,
                        error_message = EXCLUDED.error_message,
                        payload_snapshot = EXCLUDED.payload_snapshot,
                        failed_at = EXCLUDED.failed_at,
                        reviewed_at = NULL,
                        reviewed_by = NULL,
                        resolution_notes = NULL
                    """
                ),
                {
                    "id": uuid.uuid4(),
                    "jid": job_id,
                    "oid": owner_id,
                    "att": attempt_count,
                    "ecode": error_code,
                    "emsg": error_message[:2000],
                    "snap": json.dumps(payload_snapshot),
                    "now": now,
                },
            )
            await session.commit()
