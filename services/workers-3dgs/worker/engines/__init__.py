"""3D Gaussian Splatting engine abstractions and binary .ply -> .splat converter."""

import io
import zipfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

import numpy as np
from plyfile import PlyData

ProgressCallback = Callable[[str, int], Awaitable[None]]
CancelCheckCallback = Callable[[], Awaitable[bool]]


class JobCancelledInterrupt(Exception):
    """Raised when a running 3DGS job receives a user/admin cancellation signal."""


class TransientReconstructionError(Exception):
    """Retryable failure (e.g., temporary GPU OOM, storage hiccup, or worker timeout)."""

    def __init__(self, message: str, code: str = "transient_engine_error") -> None:
        super().__init__(message)
        self.code = code


class NonRetryableReconstructionError(Exception):
    """Permanent input or configuration error routed straight to DLQ without retry."""

    def __init__(self, message: str, code: str = "invalid_scene_input") -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class EngineOutputArtifact:
    artifact_type: str  # "ply" | "splat" | "cameras_json"
    content_type: str
    data: bytes
    gaussian_count: int | None = None


@dataclass
class ReconstructionResult:
    pipeline_engine: str
    pipeline_version: str
    is_mock: bool
    gaussian_count: int
    artifacts: list[EngineOutputArtifact]
    metrics: dict[str, Any] = field(default_factory=dict)


class ReconstructionEngineProtocol(Protocol):
    async def reconstruct(
        self,
        *,
        job_id: str,
        archive_bytes: bytes,
        has_colmap_poses: bool,
        params: dict[str, Any],
        on_progress: ProgressCallback,
        should_cancel: CancelCheckCallback,
    ) -> ReconstructionResult: ...


def safe_extract_zip(archive_bytes: bytes, dest_dir: Path) -> list[Path]:
    """Extracts archive entries safely while enforcing Zip-Slip and symlink rejection."""
    extracted: list[Path] = []
    dest_resolved = dest_dir.resolve()

    try:
        zf = zipfile.ZipFile(io.BytesIO(archive_bytes), "r")
    except zipfile.BadZipFile as exc:
        raise NonRetryableReconstructionError(
            "Corrupt source ZIP archive.", code="corrupt_zip"
        ) from exc

    with zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            if "\\" in info.filename or info.filename.startswith("/") or ":" in info.filename:
                raise NonRetryableReconstructionError(
                    f"Unsafe archive path '{info.filename}'.", code="unsafe_archive_path"
                )
            pure = PurePosixPath(info.filename)
            if any(p == ".." for p in pure.parts):
                raise NonRetryableReconstructionError(
                    f"Path traversal detected in '{info.filename}'.", code="zip_slip"
                )
            if "__MACOSX" in pure.parts or pure.name.lower() in {".ds_store", "thumbs.db"}:
                continue
            unix_mode = (info.external_attr >> 16) & 0o170000
            if unix_mode == 0o120000:
                raise NonRetryableReconstructionError(
                    f"Symlink '{info.filename}' prohibited.", code="symlink_rejected"
                )

            target_path = (dest_resolved / Path(*pure.parts)).resolve()
            if not str(target_path).startswith(str(dest_resolved)):
                raise NonRetryableReconstructionError(
                    f"Archive path escaped destination: '{info.filename}'.",
                    code="zip_slip",
                )
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target_path.open("wb") as dst:
                dst.write(src.read())
            extracted.append(target_path)

    return extracted


def ply_bytes_to_compact_splat(ply_bytes: bytes) -> tuple[bytes, int]:
    """Converts a standard 3DGS .ply vertex buffer into the 32-byte WebGL .splat format.

    Layout per Gaussian (32 bytes little-endian):
      - position (x, y, z): 3 x float32 (12 bytes)
      - scale (exp(scale_0..2)): 3 x float32 (12 bytes)
      - color RGBA: 4 x uint8 (4 bytes)
      - rotation quaternion (normalized u8): 4 x uint8 (4 bytes)
    """
    ply = PlyData.read(io.BytesIO(ply_bytes))
    vertex = ply["vertex"].data
    count = len(vertex)
    if count == 0:
        raise NonRetryableReconstructionError("Generated PLY contains 0 Gaussians.")

    SH_C0 = 0.28209479177387814
    pos = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=-1).astype("<f4")
    scales = np.exp(
        np.stack([vertex["scale_0"], vertex["scale_1"], vertex["scale_2"]], axis=-1)
    ).astype("<f4")

    rgb = np.clip(
        (0.5 + SH_C0 * np.stack([vertex["f_dc_0"], vertex["f_dc_1"], vertex["f_dc_2"]], axis=-1))
        * 255.0,
        0,
        255,
    ).astype(np.uint8)
    alpha = np.clip((1.0 / (1.0 + np.exp(-vertex["opacity"]))) * 255.0, 0, 255).astype(np.uint8)[
        :, None
    ]
    rgba = np.concatenate([rgb, alpha], axis=-1)

    rot = np.stack(
        [vertex["rot_0"], vertex["rot_1"], vertex["rot_2"], vertex["rot_3"]], axis=-1
    ).astype(np.float32)
    norms = np.linalg.norm(rot, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    rot_u8 = np.clip((rot / norms) * 128.0 + 128.0, 0, 255).astype(np.uint8)

    splat_dtype = np.dtype(
        [
            ("pos", "<f4", (3,)),
            ("scale", "<f4", (3,)),
            ("rgba", "u1", (4,)),
            ("rot", "u1", (4,)),
        ]
    )
    packed = np.empty(count, dtype=splat_dtype)
    packed["pos"] = pos
    packed["scale"] = scales
    packed["rgba"] = rgba
    packed["rot"] = rot_u8
    return packed.tobytes(), count
