"""Bounded asynchronous traffic job queue with concurrency control and backpressure."""

import asyncio
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any


class TrafficQueueFullError(RuntimeError):
    """Raised when the bounded ML traffic job queue has reached maximum capacity."""


@dataclass
class ScheduledJobStatus:
    job_id: str
    job_type: str
    status: str  # "queued" | "running" | "succeeded" | "failed"
    submitted_at_utc: str
    started_at_utc: str | None = None
    completed_at_utc: str | None = None
    result_summary: dict[str, Any] | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "job_type": self.job_type,
            "status": self.status,
            "submitted_at_utc": self.submitted_at_utc,
            "started_at_utc": self.started_at_utc,
            "completed_at_utc": self.completed_at_utc,
            "result_summary": self.result_summary,
            "error": self.error,
        }


class TrafficJobQueue:
    """
    Controls CPU/memory contention for scheduled training and batch prediction workloads
    using bounded queue depth and a strict concurrency semaphore.
    """

    def __init__(
        self,
        *,
        max_concurrent_jobs: int = 1,
        max_queue_depth: int = 16,
        history_limit: int = 100,
    ) -> None:
        self._max_concurrent = max_concurrent_jobs
        self._max_depth = max_queue_depth
        self._sem = asyncio.Semaphore(max_concurrent_jobs)
        self._queued_count = 0
        self._running_count = 0
        self._jobs: dict[str, ScheduledJobStatus] = {}
        self._events: dict[str, asyncio.Event] = {}
        self._order: deque[str] = deque(maxlen=history_limit)
        self._tasks: set[asyncio.Task[None]] = set()
        self.rejected_total: int = 0
        self.completed_total: int = 0
        self.failed_total: int = 0

    def submit_sync_callable(
        self,
        job_type: str,
        fn: Callable[[], dict[str, Any]],
    ) -> ScheduledJobStatus:
        if self._queued_count >= self._max_depth:
            self.rejected_total += 1
            raise TrafficQueueFullError(
                f"TrafficJobQueue saturated (queued={self._queued_count}, max={self._max_depth})."
            )

        job_id = f"job-{uuid.uuid4().hex[:12]}"
        status = ScheduledJobStatus(
            job_id=job_id,
            job_type=job_type,
            status="queued",
            submitted_at_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        if len(self._order) == self._order.maxlen:
            evicted = self._order.popleft()
            self._jobs.pop(evicted, None)
            self._events.pop(evicted, None)

        self._order.append(job_id)
        self._jobs[job_id] = status
        done_evt = asyncio.Event()
        self._events[job_id] = done_evt
        self._queued_count += 1

        task = asyncio.create_task(self._execute(job_id, fn, done_evt))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return status

    async def _execute(
        self,
        job_id: str,
        fn: Callable[[], dict[str, Any]],
        done_evt: asyncio.Event,
    ) -> None:
        rec = self._jobs[job_id]
        try:
            async with self._sem:
                self._queued_count = max(0, self._queued_count - 1)
                self._running_count += 1
                rec.status = "running"
                rec.started_at_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
                try:
                    result = await asyncio.to_thread(fn)
                    rec.status = "succeeded"
                    rec.result_summary = result
                    self.completed_total += 1
                except Exception as exc:
                    rec.status = "failed"
                    rec.error = str(exc)
                    self.failed_total += 1
                finally:
                    self._running_count = max(0, self._running_count - 1)
                    rec.completed_at_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        finally:
            done_evt.set()

    async def wait_for_job(self, job_id: str, timeout: float = 120.0) -> ScheduledJobStatus:
        evt = self._events.get(job_id)
        if evt is not None:
            await asyncio.wait_for(evt.wait(), timeout=timeout)
        rec = self._jobs.get(job_id)
        if rec is None:
            raise KeyError(f"Unknown job_id '{job_id}'")
        return rec

    def get_job(self, job_id: str) -> ScheduledJobStatus | None:
        return self._jobs.get(job_id)

    def stats(self) -> dict[str, Any]:
        return {
            "max_concurrent_jobs": self._max_concurrent,
            "max_queue_depth": self._max_depth,
            "queued_jobs": self._queued_count,
            "running_jobs": self._running_count,
            "completed_total": self.completed_total,
            "failed_total": self.failed_total,
            "rejected_total": self.rejected_total,
            "recent_jobs": [
                self._jobs[jid].to_dict() for jid in reversed(self._order) if jid in self._jobs
            ][:10],
        }
