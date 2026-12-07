"""Prometheus and JSON monitoring metrics for 3DGS queue depth, durations, DLQ, and GPU usage."""

from fastapi import APIRouter, Depends, Response
from fastapi.responses import PlainTextResponse

from app.api.v1.auth import require_roles
from app.api.v1.jobs import get_job_service
from app.db.models.user import User, UserRole
from app.schemas.jobs import ReconstructionMetricsResponse
from app.services.job_service import ReconstructionJobService

router = APIRouter(tags=["metrics"])
require_admin = require_roles(UserRole.ADMIN.value)


@router.get("/admin/jobs/metrics", response_model=ReconstructionMetricsResponse)
async def get_jobs_metrics_json(
    response: Response,
    _admin: User = Depends(require_admin),
    service: ReconstructionJobService = Depends(get_job_service),
) -> ReconstructionMetricsResponse:
    response.headers["Cache-Control"] = "no-store"
    return await service.collect_metrics()


@router.get("/metrics", response_class=PlainTextResponse)
async def get_prometheus_metrics(
    _admin: User = Depends(require_admin),
    service: ReconstructionJobService = Depends(get_job_service),
) -> PlainTextResponse:
    snap = await service.collect_metrics()
    lines: list[str] = [
        "# HELP geo_3dgs_queue_depth Number of pending 3DGS jobs in arq Redis queue",
        "# TYPE geo_3dgs_queue_depth gauge",
        f"geo_3dgs_queue_depth {snap.queue_depth}",
        "# HELP geo_3dgs_dlq_unreviewed_total Unreviewed dead-lettered 3DGS jobs",
        "# TYPE geo_3dgs_dlq_unreviewed_total gauge",
        f"geo_3dgs_dlq_unreviewed_total {snap.dlq_unreviewed_count}",
        "# HELP geo_3dgs_jobs_total Total 3DGS reconstruction jobs by status",
        "# TYPE geo_3dgs_jobs_total gauge",
    ]
    for st_name, cnt in sorted(snap.jobs_by_status.items()):
        lines.append(f'geo_3dgs_jobs_total{{status="{st_name}"}} {cnt}')

    lines.extend(
        [
            "# HELP geo_3dgs_job_duration_seconds_avg Average completed 3DGS job duration",
            "# TYPE geo_3dgs_job_duration_seconds_avg gauge",
            f"geo_3dgs_job_duration_seconds_avg {snap.duration_seconds.avg_seconds}",
            "# HELP geo_3dgs_job_duration_seconds_p95 95th percentile 3DGS job duration",
            "# TYPE geo_3dgs_job_duration_seconds_p95 gauge",
            f"geo_3dgs_job_duration_seconds_p95 {snap.duration_seconds.p95_seconds}",
            "# HELP geo_3dgs_job_duration_seconds_max Maximum 3DGS job duration",
            "# TYPE geo_3dgs_job_duration_seconds_max gauge",
            f"geo_3dgs_job_duration_seconds_max {snap.duration_seconds.max_seconds}",
            "# HELP geo_3dgs_gpu_utilization_percent Worker GPU compute utilization",
            "# TYPE geo_3dgs_gpu_utilization_percent gauge",
            "# HELP geo_3dgs_gpu_memory_used_mb Worker GPU VRAM used in MiB",
            "# TYPE geo_3dgs_gpu_memory_used_mb gauge",
            "# HELP geo_3dgs_gpu_memory_total_mb Worker GPU total VRAM in MiB",
            "# TYPE geo_3dgs_gpu_memory_total_mb gauge",
        ]
    )

    for hb in snap.workers_gpu:
        wid = str(hb.get("worker_id", "unknown"))
        gpu = hb.get("gpu") or {}
        if gpu.get("available"):
            util = float(gpu.get("utilization_percent", 0.0))
            used = float(gpu.get("memory_used_mb", 0.0))
            total = float(gpu.get("memory_total_mb", 0.0))
            lines.append(f'geo_3dgs_gpu_utilization_percent{{worker_id="{wid}"}} {util}')
            lines.append(f'geo_3dgs_gpu_memory_used_mb{{worker_id="{wid}"}} {used}')
            lines.append(f'geo_3dgs_gpu_memory_total_mb{{worker_id="{wid}"}} {total}')

    return PlainTextResponse(
        content="\n".join(lines) + "\n",
        media_type="text/plain; version=0.0.4",
        headers={"Cache-Control": "no-store"},
    )
