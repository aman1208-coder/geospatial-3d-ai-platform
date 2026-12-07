"""Nerfstudio `splatfacto` + `gsplat` (Apache-2.0) GPU subprocess reconstruction engine."""

import asyncio
import json
import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any

from worker.config import settings
from worker.engines import (
    CancelCheckCallback,
    EngineOutputArtifact,
    JobCancelledInterrupt,
    NonRetryableReconstructionError,
    ProgressCallback,
    ReconstructionResult,
    TransientReconstructionError,
    ply_bytes_to_compact_splat,
    safe_extract_zip,
)
from worker.engines.cpu_mock_engine import CpuMockReconstructionEngine
from worker.telemetry import sample_gpu_telemetry

logger = logging.getLogger(__name__)


async def _run_cancellable_subprocess(
    cmd: list[str],
    *,
    cwd: Path,
    should_cancel: CancelCheckCallback,
) -> str:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(cwd),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    output_lines: list[str] = []
    try:
        while True:
            if await should_cancel():
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=5.0)
                except TimeoutError:
                    proc.kill()
                raise JobCancelledInterrupt("Terminated 3DGS subprocess on cancel signal.")

            if proc.stdout is None:
                break
            try:
                line_bytes = await asyncio.wait_for(proc.stdout.readline(), timeout=1.0)
            except TimeoutError:
                if proc.returncode is not None:
                    break
                continue

            if not line_bytes:
                break
            output_lines.append(line_bytes.decode("utf-8", errors="replace").rstrip())

        rc = await proc.wait()
        tail = "\n".join(output_lines[-20:])
        if rc != 0:
            if "out of memory" in tail.lower() or "cuda error" in tail.lower():
                raise TransientReconstructionError(
                    f"GPU runtime failure during '{cmd[0]}': {tail[-400:]}",
                    code="gpu_runtime_error",
                )
            raise NonRetryableReconstructionError(
                f"Subprocess '{cmd[0]}' exited with code {rc}: {tail[-400:]}",
                code="splatfacto_cli_failed",
            )
        return tail
    except asyncio.CancelledError:
        proc.kill()
        raise


class NerfstudioSplatfactoEngine:
    """Executes Apache-2.0 Nerfstudio `splatfacto` on CUDA GPUs, or labeled CPU mock in dev."""

    pipeline_engine = "nerfstudio-splatfacto"
    pipeline_version = "nerfstudio-1.1-gsplat-cu124"

    def __init__(self, *, allow_cpu_mock: bool | None = None) -> None:
        self._allow_mock = (
            settings.reconstruction_allow_cpu_mock if allow_cpu_mock is None else allow_cpu_mock
        )
        self._cpu_mock = CpuMockReconstructionEngine()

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
        if settings.reconstruction_engine == "cpu_mock":
            return await self._cpu_mock.reconstruct(
                job_id=job_id,
                archive_bytes=archive_bytes,
                has_colmap_poses=has_colmap_poses,
                params=params,
                on_progress=on_progress,
                should_cancel=should_cancel,
            )

        gpu_info = await sample_gpu_telemetry()
        ns_train_path = shutil.which(settings.nerfstudio_train_bin)
        if not gpu_info.get("available") or not ns_train_path:
            if self._allow_mock and settings.environment in ("development", "test"):
                logger.warning(
                    "CUDA GPU or '%s' missing; delegating job '%s' to CpuMockReconstructionEngine.",
                    settings.nerfstudio_train_bin,
                    job_id,
                )
                return await self._cpu_mock.reconstruct(
                    job_id=job_id,
                    archive_bytes=archive_bytes,
                    has_colmap_poses=has_colmap_poses,
                    params=params,
                    on_progress=on_progress,
                    should_cancel=should_cancel,
                )
            raise TransientReconstructionError(
                "CUDA GPU or Nerfstudio splatfacto CLI is unavailable on this worker.",
                code="gpu_or_cli_unavailable",
            )

        base_scratch = Path(settings.work_scratch_dir)
        base_scratch.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(
            prefix=f"splatfacto_{job_id[:8]}_", dir=str(base_scratch)
        ) as tmp:
            work_dir = Path(tmp)
            raw_dir = work_dir / "raw"
            data_dir = work_dir / "processed"
            train_dir = work_dir / "outputs"
            export_dir = work_dir / "exported"
            for d in (raw_dir, data_dir, train_dir, export_dir):
                d.mkdir(parents=True, exist_ok=True)

            await on_progress("extracting_source_archive", 10)
            safe_extract_zip(archive_bytes, raw_dir)

            if has_colmap_poses:
                data_dir = raw_dir
                await on_progress("verified_colmap_poses", 30)
            else:
                await on_progress("running_colmap_pose_estimation", 20)
                await _run_cancellable_subprocess(
                    [
                        settings.nerfstudio_process_bin,
                        "images",
                        "--data",
                        str(raw_dir),
                        "--output-dir",
                        str(data_dir),
                    ],
                    cwd=work_dir,
                    should_cancel=should_cancel,
                )

            max_iters = int(params.get("max_iterations", settings.splatfacto_max_iterations))
            max_iters = max(500, min(max_iters, 30000))
            await on_progress("training_splatfacto_gaussians", 55)
            await _run_cancellable_subprocess(
                [
                    settings.nerfstudio_train_bin,
                    "splatfacto",
                    "--data",
                    str(data_dir),
                    "--output-dir",
                    str(train_dir),
                    "--max-num-iterations",
                    str(max_iters),
                    "--vis",
                    "tensorboard",
                ],
                cwd=work_dir,
                should_cancel=should_cancel,
            )

            configs = list(train_dir.rglob("config.yml"))
            if not configs:
                raise TransientReconstructionError(
                    "Nerfstudio training finished without writing config.yml."
                )

            await on_progress("exporting_ply_and_splat", 85)
            await _run_cancellable_subprocess(
                [
                    settings.nerfstudio_export_bin,
                    "gaussian-splat",
                    "--load-config",
                    str(configs[0]),
                    "--output-dir",
                    str(export_dir),
                ],
                cwd=work_dir,
                should_cancel=should_cancel,
            )

            ply_files = list(export_dir.glob("*.ply"))
            if not ply_files:
                raise TransientReconstructionError("ns-export produced no .ply file.")

            ply_bytes = ply_files[0].read_bytes()
            splat_bytes, count = ply_bytes_to_compact_splat(ply_bytes)
            end_gpu = await sample_gpu_telemetry()

            meta_bytes = json.dumps(
                {
                    "job_id": job_id,
                    "is_mock": False,
                    "max_iterations": max_iters,
                    "gaussian_count": count,
                    "gpu": end_gpu,
                },
                indent=2,
            ).encode("utf-8")

            return ReconstructionResult(
                pipeline_engine=self.pipeline_engine,
                pipeline_version=self.pipeline_version,
                is_mock=False,
                gaussian_count=count,
                artifacts=[
                    EngineOutputArtifact(
                        artifact_type="ply",
                        content_type="application/octet-stream",
                        data=ply_bytes,
                        gaussian_count=count,
                    ),
                    EngineOutputArtifact(
                        artifact_type="splat",
                        content_type="application/octet-stream",
                        data=splat_bytes,
                        gaussian_count=count,
                    ),
                    EngineOutputArtifact(
                        artifact_type="cameras_json",
                        content_type="application/json",
                        data=meta_bytes,
                        gaussian_count=None,
                    ),
                ],
                metrics={"max_iterations": max_iters, "gaussian_count": count, "gpu": end_gpu},
            )
