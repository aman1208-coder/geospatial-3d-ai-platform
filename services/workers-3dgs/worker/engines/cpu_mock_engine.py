"""Explicitly labeled local CPU development mock 3DGS engine.

Produces spec-valid binary 3DGS .ply (via plyfile) and 32-byte .splat WebGL buffers
with `is_mock=True` so storage, checksums, signed URLs, and WebSockets can be verified
end-to-end on machines without an NVIDIA CUDA GPU.
"""

import hashlib
import io
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from plyfile import PlyData, PlyElement

from worker.engines import (
    CancelCheckCallback,
    EngineOutputArtifact,
    JobCancelledInterrupt,
    NonRetryableReconstructionError,
    ProgressCallback,
    ReconstructionResult,
    ply_bytes_to_compact_splat,
    safe_extract_zip,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _generate_synthetic_3dgs_ply(seed: int, num_gaussians: int) -> bytes:
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0.0, 2.0 * np.pi, size=num_gaussians)
    phi = rng.uniform(-0.5 * np.pi, 0.5 * np.pi, size=num_gaussians)
    radius = rng.normal(loc=2.0, scale=0.15, size=num_gaussians)

    x = (radius * np.cos(phi) * np.cos(theta)).astype("<f4")
    y = (radius * np.cos(phi) * np.sin(theta)).astype("<f4")
    z = (radius * np.sin(phi)).astype("<f4")
    zeros = np.zeros(num_gaussians, dtype="<f4")

    f_dc_0 = rng.normal(0.2, 0.4, size=num_gaussians).astype("<f4")
    f_dc_1 = rng.normal(0.5, 0.4, size=num_gaussians).astype("<f4")
    f_dc_2 = rng.normal(0.8, 0.4, size=num_gaussians).astype("<f4")
    opacity = rng.uniform(1.5, 3.0, size=num_gaussians).astype("<f4")
    scale = rng.uniform(-4.5, -3.2, size=(num_gaussians, 3)).astype("<f4")

    rot = np.zeros((num_gaussians, 4), dtype="<f4")
    rot[:, 0] = 1.0

    vertex_dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("nx", "<f4"),
            ("ny", "<f4"),
            ("nz", "<f4"),
            ("f_dc_0", "<f4"),
            ("f_dc_1", "<f4"),
            ("f_dc_2", "<f4"),
            ("opacity", "<f4"),
            ("scale_0", "<f4"),
            ("scale_1", "<f4"),
            ("scale_2", "<f4"),
            ("rot_0", "<f4"),
            ("rot_1", "<f4"),
            ("rot_2", "<f4"),
            ("rot_3", "<f4"),
        ]
    )
    vertices = np.empty(num_gaussians, dtype=vertex_dtype)
    vertices["x"], vertices["y"], vertices["z"] = x, y, z
    vertices["nx"], vertices["ny"], vertices["nz"] = zeros, zeros, zeros
    vertices["f_dc_0"], vertices["f_dc_1"], vertices["f_dc_2"] = f_dc_0, f_dc_1, f_dc_2
    vertices["opacity"] = opacity
    vertices["scale_0"], vertices["scale_1"], vertices["scale_2"] = (
        scale[:, 0],
        scale[:, 1],
        scale[:, 2],
    )
    vertices["rot_0"], vertices["rot_1"], vertices["rot_2"], vertices["rot_3"] = (
        rot[:, 0],
        rot[:, 1],
        rot[:, 2],
        rot[:, 3],
    )

    el = PlyElement.describe(vertices, "vertex")
    out = io.BytesIO()
    PlyData([el], text=False).write(out)
    return out.getvalue()


class CpuMockReconstructionEngine:
    pipeline_engine = "cpu-mock-splatfacto"
    pipeline_version = "0.1.0-cpu-mock"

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
        await on_progress("extracting_source_archive", 10)
        if await should_cancel():
            raise JobCancelledInterrupt("Cancelled prior to extraction.")

        with tempfile.TemporaryDirectory(prefix=f"3dgs_mock_{job_id[:8]}_") as tmp:
            extracted = safe_extract_zip(archive_bytes, Path(tmp))
            images = [p for p in extracted if p.suffix.lower() in IMAGE_EXTS]
            if len(images) < 3:
                raise NonRetryableReconstructionError(
                    f"At least 3 images required; found {len(images)}."
                )

            await on_progress(
                "skipping_colmap_using_poses" if has_colmap_poses else "estimating_poses_cpu_mock",
                35,
            )
            if await should_cancel():
                raise JobCancelledInterrupt("Cancelled during pose estimation stage.")

            await on_progress("optimizing_gaussians_cpu_mock", 70)
            if await should_cancel():
                raise JobCancelledInterrupt("Cancelled during Gaussian optimization stage.")

            seed = int(hashlib.sha256(archive_bytes[:4096]).hexdigest()[:8], 16)
            requested_pts = int(params.get("mock_gaussians", min(2048, len(images) * 128)))
            num_gaussians = max(64, min(requested_pts, 8192))

            ply_bytes = _generate_synthetic_3dgs_ply(seed=seed, num_gaussians=num_gaussians)
            splat_bytes, count = ply_bytes_to_compact_splat(ply_bytes)

            await on_progress("packaging_3dgs_artifacts", 90)
            cameras_doc = json.dumps(
                {
                    "job_id": job_id,
                    "is_mock": True,
                    "input_images": len(images),
                    "has_colmap_poses": has_colmap_poses,
                    "pipeline_engine": self.pipeline_engine,
                    "pipeline_version": self.pipeline_version,
                },
                indent=2,
            ).encode("utf-8")

            return ReconstructionResult(
                pipeline_engine=self.pipeline_engine,
                pipeline_version=self.pipeline_version,
                is_mock=True,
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
                        data=cameras_doc,
                        gaussian_count=None,
                    ),
                ],
                metrics={
                    "is_mock": True,
                    "input_images": len(images),
                    "gaussian_count": count,
                },
            )
