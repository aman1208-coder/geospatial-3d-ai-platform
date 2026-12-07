"""Streaming upload size enforcement, magic-byte MIME checks, and ZIP archive safety."""

import hashlib
import io
import zipfile
from dataclasses import dataclass
from pathlib import PurePosixPath

from fastapi import UploadFile

from app.core.exceptions import PayloadTooLargeError, ValidationAppError

ZIP_MAGIC_PREFIXES = (b"PK\x03\x04",)
JPEG_MAGIC = b"\xff\xd8\xff"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

ALLOWED_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})
ALLOWED_POSE_FILENAMES: frozenset[str] = frozenset(
    {
        "transforms.json",
        "transforms_train.json",
        "cameras.bin",
        "images.bin",
        "points3d.bin",
        "cameras.txt",
        "images.txt",
        "points3d.txt",
    }
)
IGNORED_METADATA_NAMES: frozenset[str] = frozenset({".ds_store", "thumbs.db"})


@dataclass(frozen=True)
class ValidatedArchiveMetadata:
    size_bytes: int
    sha256: str
    image_count: int
    has_colmap_poses: bool


def _verify_image_magic(ext: str, header: bytes, entry_name: str) -> None:
    if ext in (".jpg", ".jpeg"):
        if not header.startswith(JPEG_MAGIC):
            raise ValidationAppError(
                f"Archive entry '{entry_name}' failed JPEG magic-byte verification."
            )
    elif ext == ".png":
        if not header.startswith(PNG_MAGIC):
            raise ValidationAppError(
                f"Archive entry '{entry_name}' failed PNG magic-byte verification."
            )
    elif ext == ".webp":
        if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WEBP":
            raise ValidationAppError(
                f"Archive entry '{entry_name}' failed WebP magic-byte verification."
            )


def _validate_safe_member_path(raw_filename: str) -> PurePosixPath:
    if "\x00" in raw_filename or "\\" in raw_filename:
        raise ValidationAppError(f"Archive contains unsafe path characters in '{raw_filename}'.")
    if raw_filename.startswith("/") or ":" in raw_filename:
        raise ValidationAppError(
            f"Archive contains disallowed absolute or drive path '{raw_filename}'."
        )
    pure = PurePosixPath(raw_filename)
    if any(part == ".." for part in pure.parts):
        raise ValidationAppError(
            f"Zip-Slip path traversal detected in archive member '{raw_filename}'."
        )
    return pure


async def read_and_validate_upload_zip(
    upload: UploadFile,
    *,
    max_upload_bytes: int,
    max_uncompressed_bytes: int,
    max_compression_ratio: float,
    min_images: int,
    max_files: int,
) -> tuple[bytes, ValidatedArchiveMetadata]:
    hasher = hashlib.sha256()
    buffer = bytearray()
    chunk_size = 64 * 1024

    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        if len(buffer) + len(chunk) > max_upload_bytes:
            raise PayloadTooLargeError(
                f"Upload exceeds maximum allowed size of {max_upload_bytes} bytes."
            )
        buffer.extend(chunk)
        hasher.update(chunk)

    raw_bytes = bytes(buffer)
    if len(raw_bytes) < 22 or not raw_bytes.startswith(ZIP_MAGIC_PREFIXES):
        raise ValidationAppError(
            "Uploaded file must be a valid non-empty ZIP archive (failed magic-byte check)."
        )

    try:
        zf = zipfile.ZipFile(io.BytesIO(raw_bytes), mode="r")
    except zipfile.BadZipFile as exc:
        raise ValidationAppError("Uploaded ZIP archive is corrupt or unreadable.") from exc

    with zf:
        infos = zf.infolist()
        if len(infos) > max_files:
            raise ValidationAppError(
                f"Archive contains {len(infos)} entries, exceeding limit of {max_files}."
            )

        total_uncompressed = 0
        total_compressed = 0
        image_count = 0
        pose_files_found: set[str] = set()

        for info in infos:
            pure_path = _validate_safe_member_path(info.filename)
            if info.is_dir():
                continue

            # Reject encrypted ZIP entries
            if info.flag_bits & 0x1:
                raise ValidationAppError(
                    "Password-protected or encrypted ZIP archives are not permitted."
                )

            # Reject POSIX symbolic links inside archives
            unix_mode = (info.external_attr >> 16) & 0o170000
            if unix_mode == 0o120000:
                raise ValidationAppError(
                    f"Symbolic link entry '{info.filename}' is prohibited inside upload archives."
                )

            # Skip macOS resource fork metadata files safely after path check
            if "__MACOSX" in pure_path.parts or pure_path.name.lower() in IGNORED_METADATA_NAMES:
                continue

            total_uncompressed += info.file_size
            total_compressed += max(1, info.compress_size)
            if total_uncompressed > max_uncompressed_bytes:
                raise PayloadTooLargeError(
                    f"Uncompressed archive size exceeds {max_uncompressed_bytes} bytes limit."
                )

            entry_ratio = info.file_size / max(1, info.compress_size)
            if info.file_size > 1024 * 1024 and entry_ratio > max_compression_ratio:
                raise ValidationAppError(
                    f"Suspicious compression ratio ({entry_ratio:.1f}:1) in '{info.filename}'."
                )

            lower_name = pure_path.name.lower()
            ext = pure_path.suffix.lower()

            if ext in ALLOWED_IMAGE_EXTENSIONS:
                if info.file_size < 16:
                    raise ValidationAppError(f"Image '{info.filename}' is truncated or empty.")
                with zf.open(info, "r") as member_fp:
                    header = member_fp.read(16)
                _verify_image_magic(ext, header, info.filename)
                image_count += 1
            elif lower_name in ALLOWED_POSE_FILENAMES:
                pose_files_found.add(lower_name)
            else:
                raise ValidationAppError(
                    f"Unsupported file '{info.filename}' in archive. "
                    "Only JPEG/PNG/WebP images and COLMAP/transforms pose files are allowed."
                )

        overall_ratio = total_uncompressed / max(1, total_compressed)
        if total_uncompressed > 1024 * 1024 and overall_ratio > max_compression_ratio:
            raise ValidationAppError(
                f"Archive compression ratio ({overall_ratio:.1f}:1) exceeds safety threshold."
            )

        if image_count < min_images:
            raise ValidationAppError(
                f"Archive must contain at least {min_images} valid images (found {image_count})."
            )

        has_poses = "transforms.json" in pose_files_found or (
            ("cameras.bin" in pose_files_found and "images.bin" in pose_files_found)
            or ("cameras.txt" in pose_files_found and "images.txt" in pose_files_found)
        )

    return raw_bytes, ValidatedArchiveMetadata(
        size_bytes=len(raw_bytes),
        sha256=hasher.hexdigest(),
        image_count=image_count,
        has_colmap_poses=has_poses,
    )
