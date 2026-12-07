"""NVIDIA GPU telemetry sampler (`nvidia-smi`) and Redis worker heartbeat publisher."""

import asyncio
import json
import shutil
from datetime import UTC, datetime
from typing import Any

from redis.asyncio import Redis

from worker.config import settings


async def sample_gpu_telemetry() -> dict[str, Any]:
    smi_bin = shutil.which("nvidia-smi")
    if not smi_bin:
        return {"available": False, "reason": "nvidia_smi_not_found"}

    try:
        proc = await asyncio.create_subprocess_exec(
            smi_bin,
            "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu",
            "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=2.5)
        if proc.returncode != 0 or not stdout:
            return {"available": False, "reason": "nvidia_smi_error"}

        first_line = stdout.decode("utf-8", errors="replace").strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 6:
            return {"available": False, "reason": "unrecognized_smi_output"}

        return {
            "available": True,
            "gpu_index": int(parts[0]),
            "gpu_name": parts[1],
            "utilization_percent": float(parts[2]),
            "memory_used_mb": float(parts[3]),
            "memory_total_mb": float(parts[4]),
            "temperature_celsius": float(parts[5]),
        }
    except (OSError, TimeoutError, ValueError):
        return {"available": False, "reason": "probe_failed"}


async def publish_worker_heartbeat(
    redis_client: Redis,
    *,
    worker_id: str | None = None,
    active_job_id: str | None = None,
) -> dict[str, Any]:
    wid = worker_id or settings.worker_id
    gpu_info = await sample_gpu_telemetry()
    payload: dict[str, Any] = {
        "worker_id": wid,
        "active_job_id": active_job_id,
        "engine_mode": settings.reconstruction_engine,
        "gpu": gpu_info,
        "timestamp": datetime.now(UTC).isoformat(),
    }
    await redis_client.set(
        f"geo:3dgs:workers:heartbeat:{wid}",
        json.dumps(payload),
        ex=max(30, settings.gpu_heartbeat_interval_seconds * 3),
    )
    return payload
