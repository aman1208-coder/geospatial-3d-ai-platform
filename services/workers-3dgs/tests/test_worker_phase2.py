"""Tests for /services/workers-3dgs pipeline, .ply/.splat mock, retries, and DLQ."""

import asyncio
import io
import uuid
import zipfile
from typing import Any

import fakeredis.aioredis
import pytest
from arq import Retry
from plyfile import PlyData
from pydantic import ValidationError

from worker.config import WorkerSettingsConfig
from worker.db import ClaimedJob, PersistedArtifactSpec
from worker.engines import (
    CancelCheckCallback,
    ProgressCallback,
    ReconstructionResult,
    TransientReconstructionError,
)
from worker.engines.cpu_mock_engine import CpuMockReconstructionEngine
from worker.pipeline import ReconstructionWorkerPipeline

VALID_JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 64


def _build_valid_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("a.jpg", VALID_JPEG)
        zf.writestr("b.jpg", VALID_JPEG)
        zf.writestr("c.jpg", VALID_JPEG)
    return buf.getvalue()


class FakeWorkerJobStore:
    def __init__(self, job: ClaimedJob) -> None:
        self.job = job
        self.status = "queued"
        self.cancel_requested = False
        self.stages: list[tuple[str, int]] = []
        self.persisted_artifacts: list[PersistedArtifactSpec] = []
        self.dlq_entries: list[dict[str, Any]] = []
        self.pipeline_version: str | None = None
        self.is_mock: bool | None = None

    async def claim_job(self, job_id: uuid.UUID) -> ClaimedJob | None:
        if self.status != "queued" or self.cancel_requested or job_id != self.job.id:
            return None
        self.status = "running"
        self.job.attempt_count += 1
        return self.job

    async def is_cancel_requested(self, _job_id: uuid.UUID) -> bool:
        return self.cancel_requested

    async def update_progress(
        self, _job_id: uuid.UUID, *, stage: str, progress_percent: int
    ) -> None:
        self.stages.append((stage, progress_percent))

    async def complete_succeeded(
        self,
        _job_id: uuid.UUID,
        *,
        pipeline_engine: str,
        pipeline_version: str,
        is_mock: bool,
        metrics: dict[str, Any],
        artifacts: list[PersistedArtifactSpec],
    ) -> None:
        self.status = "succeeded"
        self.pipeline_version = f"{pipeline_engine}:{pipeline_version}"
        self.is_mock = is_mock
        self.persisted_artifacts = list(artifacts)

    async def mark_cancelled(self, _job_id: uuid.UUID) -> None:
        self.status = "cancelled"

    async def mark_retry_queued(
        self, _job_id: uuid.UUID, *, error_code: str, error_message: str
    ) -> None:
        self.status = "queued"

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
        self.status = "failed"
        self.dlq_entries.append(
            {
                "job_id": job_id,
                "owner_id": owner_id,
                "attempt_count": attempt_count,
                "error_code": error_code,
            }
        )


class FakeWorkerStorage:
    def __init__(self, source_zip: bytes) -> None:
        self.objects: dict[tuple[str, str], bytes] = {
            ("raw-imagery", "uploads/job/source.zip"): source_zip
        }
        self.metadata: dict[tuple[str, str], dict[str, str]] = {}

    async def get_bytes(self, *, bucket: str, key: str) -> bytes:
        return self.objects[(bucket, key)]

    async def put_bytes(
        self,
        *,
        bucket: str,
        key: str,
        data: bytes,
        content_type: str,
        metadata: dict[str, str],
        is_public: bool,
    ) -> None:
        self.objects[(bucket, key)] = data
        self.metadata[(bucket, key)] = metadata


async def test_cpu_mock_pipeline_generates_valid_ply_and_splat_and_traces_version() -> None:
    jid = uuid.uuid4()
    claimed = ClaimedJob(
        id=jid,
        owner_id=uuid.uuid4(),
        visibility="private",
        source_bucket="raw-imagery",
        source_key="uploads/job/source.zip",
        has_colmap_poses=False,
        attempt_count=0,
        max_retries=2,
        timeout_seconds=30,
        cancel_requested=False,
        params={"mock_gaussians": 128},
    )
    store = FakeWorkerJobStore(claimed)
    storage = FakeWorkerStorage(_build_valid_zip())
    fake_redis = fakeredis.aioredis.FakeRedis(decode_responses=True)

    pipeline = ReconstructionWorkerPipeline(
        job_store=store,
        storage=storage,
        engine=CpuMockReconstructionEngine(),
        pubsub_redis=fake_redis,
    )

    res = await pipeline.execute_job(jid)
    assert res["status"] == "succeeded"
    assert res["is_mock"] is True
    assert res["gaussian_count"] == 128
    assert store.status == "succeeded"
    assert store.pipeline_version == "cpu-mock-splatfacto:0.1.0-cpu-mock"

    by_type = {a.artifact_type: a for a in store.persisted_artifacts}
    assert {"ply", "splat", "cameras_json"} == set(by_type.keys())

    # Verify generated .ply parses via plyfile and .splat equals 32 * 128 bytes
    ply_bytes = storage.objects[(by_type["ply"].bucket, by_type["ply"].object_key)]
    parsed_ply = PlyData.read(io.BytesIO(ply_bytes))
    assert len(parsed_ply["vertex"].data) == 128

    splat_bytes = storage.objects[(by_type["splat"].bucket, by_type["splat"].object_key)]
    assert len(splat_bytes) == 128 * 32


async def test_transient_failures_retry_up_to_limit_then_route_to_dlq() -> None:
    class FailingGpuEngine:
        async def reconstruct(
            self,
            *,
            job_id: str,
            archive_bytes: bytes,
            has_colmap_poses: bool,
            params: dict[str, Any],
            on_progress: ProgressCallback,
            should_cancel: CancelCheckCallback,
        ) -> ReconstructionResult:
            raise TransientReconstructionError("CUDA out of memory", code="gpu_oom")

    jid = uuid.uuid4()
    claimed = ClaimedJob(
        id=jid,
        owner_id=uuid.uuid4(),
        visibility="private",
        source_bucket="raw-imagery",
        source_key="uploads/job/source.zip",
        has_colmap_poses=False,
        attempt_count=0,
        max_retries=1,  # 1 initial attempt + 1 retry = 2 total attempts before DLQ
        timeout_seconds=30,
        cancel_requested=False,
        params={},
    )
    store = FakeWorkerJobStore(claimed)
    storage = FakeWorkerStorage(_build_valid_zip())
    fake_redis = fakeredis.aioredis.FakeRedis(decode_responses=True)

    pipeline = ReconstructionWorkerPipeline(
        job_store=store,
        storage=storage,
        engine=FailingGpuEngine(),
        pubsub_redis=fake_redis,
    )

    # Attempt 1 -> raises arq.Retry and re-queues
    with pytest.raises(Retry):
        await pipeline.execute_job(jid)
    assert store.status == "queued"
    assert len(store.dlq_entries) == 0

    # Attempt 2 -> exhausts max_retries=1 -> transitions to failed & inserts DLQ record
    final = await pipeline.execute_job(jid)
    assert final["status"] == "failed"
    assert store.status == "failed"
    assert len(store.dlq_entries) == 1
    assert store.dlq_entries[0]["error_code"] == "gpu_oom"
    assert await fake_redis.llen("geo:3dgs:dlq") == 1


async def test_timeout_and_cancellation_handling() -> None:
    class SlowEngine:
        async def reconstruct(
            self,
            *,
            job_id: str,
            archive_bytes: bytes,
            has_colmap_poses: bool,
            params: dict[str, Any],
            on_progress: ProgressCallback,
            should_cancel: CancelCheckCallback,
        ) -> ReconstructionResult:
            await asyncio.sleep(5.0)
            raise AssertionError("Should have timed out")

    jid = uuid.uuid4()
    claimed = ClaimedJob(
        id=jid,
        owner_id=uuid.uuid4(),
        visibility="private",
        source_bucket="raw-imagery",
        source_key="uploads/job/source.zip",
        has_colmap_poses=False,
        attempt_count=0,
        max_retries=0,
        timeout_seconds=1,
        cancel_requested=False,
        params={},
    )
    store = FakeWorkerJobStore(claimed)
    storage = FakeWorkerStorage(_build_valid_zip())
    fake_redis = fakeredis.aioredis.FakeRedis(decode_responses=True)

    pipeline = ReconstructionWorkerPipeline(
        job_store=store,
        storage=storage,
        engine=SlowEngine(),
        pubsub_redis=fake_redis,
    )
    res = await pipeline.execute_job(jid)
    assert res["status"] == "failed"
    assert res["error_code"] == "job_timeout"

    # Cancellation mid-run marks cancelled without uploading outputs
    cancel_jid = uuid.uuid4()
    cancel_claimed = ClaimedJob(
        id=cancel_jid,
        owner_id=uuid.uuid4(),
        visibility="private",
        source_bucket="raw-imagery",
        source_key="uploads/job/source.zip",
        has_colmap_poses=False,
        attempt_count=0,
        max_retries=1,
        timeout_seconds=10,
        cancel_requested=False,
        params={},
    )
    cancel_store = FakeWorkerJobStore(cancel_claimed)

    class CancellingEngine:
        async def reconstruct(
            self,
            *,
            job_id: str,
            archive_bytes: bytes,
            has_colmap_poses: bool,
            params: dict[str, Any],
            on_progress: ProgressCallback,
            should_cancel: CancelCheckCallback,
        ) -> ReconstructionResult:
            cancel_store.cancel_requested = True
            return await CpuMockReconstructionEngine().reconstruct(
                job_id=job_id,
                archive_bytes=archive_bytes,
                has_colmap_poses=has_colmap_poses,
                params=params,
                on_progress=on_progress,
                should_cancel=should_cancel,
            )

    cancel_pipeline = ReconstructionWorkerPipeline(
        job_store=cancel_store,
        storage=FakeWorkerStorage(_build_valid_zip()),
        engine=CancellingEngine(),
        pubsub_redis=fake_redis,
    )
    cancel_res = await cancel_pipeline.execute_job(cancel_jid)
    assert cancel_res["status"] == "cancelled"
    assert cancel_store.status == "cancelled"
    assert len(cancel_store.persisted_artifacts) == 0


def test_worker_production_guard_rejects_cpu_mock() -> None:
    with pytest.raises(ValidationError):
        WorkerSettingsConfig(
            environment="production",
            reconstruction_allow_cpu_mock=True,
        )
