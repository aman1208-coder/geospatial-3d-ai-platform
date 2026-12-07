"""Tests for Phase 2 archive magic-byte validation, Zip-Slip/symlink safety, and size limits."""

import io
import zipfile

import pytest
from fastapi import UploadFile

from app.core.archive_validator import read_and_validate_upload_zip
from app.core.exceptions import PayloadTooLargeError, ValidationAppError

VALID_JPEG_BYTES = b"\xff\xd8\xff\xe0" + b"\x00" * 64
VALID_PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


def make_zip_bytes(entries: dict[str, bytes], *, symlink_name: str | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            zf.writestr(name, content)
        if symlink_name:
            info = zipfile.ZipInfo(symlink_name)
            info.create_system = 3
            info.external_attr = 0o120777 << 16
            zf.writestr(info, "/etc/passwd")
    return buf.getvalue()


async def test_valid_multiview_zip_with_transforms_passes() -> None:
    archive = make_zip_bytes(
        {
            "images/frame_01.jpg": VALID_JPEG_BYTES,
            "images/frame_02.jpg": VALID_JPEG_BYTES,
            "images/frame_03.png": VALID_PNG_BYTES,
            "transforms.json": b'{"frames": []}',
        }
    )
    upload = UploadFile(filename="capture.zip", file=io.BytesIO(archive))
    raw, meta = await read_and_validate_upload_zip(
        upload,
        max_upload_bytes=10 * 1024 * 1024,
        max_uncompressed_bytes=50 * 1024 * 1024,
        max_compression_ratio=50.0,
        min_images=3,
        max_files=100,
    )
    assert len(raw) == meta.size_bytes
    assert meta.image_count == 3
    assert meta.has_colmap_poses is True


async def test_rejects_non_zip_oversize_zip_slip_symlinks_and_fake_magic() -> None:
    # 1. Non-ZIP file disguised with .zip filename
    non_zip = UploadFile(filename="fake.zip", file=io.BytesIO(b"not a zip file at all!!"))
    with pytest.raises(ValidationAppError, match="magic-byte"):
        await read_and_validate_upload_zip(
            non_zip,
            max_upload_bytes=1024 * 1024,
            max_uncompressed_bytes=10 * 1024 * 1024,
            max_compression_ratio=50.0,
            min_images=3,
            max_files=100,
        )

    # 2. Upload exceeding max_upload_bytes returns 413 PayloadTooLargeError
    valid_zip = make_zip_bytes(
        {
            "1.jpg": VALID_JPEG_BYTES,
            "2.jpg": VALID_JPEG_BYTES,
            "3.jpg": VALID_JPEG_BYTES,
        }
    )
    oversize = UploadFile(filename="huge.zip", file=io.BytesIO(valid_zip))
    with pytest.raises(PayloadTooLargeError):
        await read_and_validate_upload_zip(
            oversize,
            max_upload_bytes=32,
            max_uncompressed_bytes=10 * 1024 * 1024,
            max_compression_ratio=50.0,
            min_images=3,
            max_files=100,
        )

    # 3. Zip-Slip traversal (`../`)
    slip_zip = make_zip_bytes(
        {
            "../../evil.jpg": VALID_JPEG_BYTES,
            "2.jpg": VALID_JPEG_BYTES,
            "3.jpg": VALID_JPEG_BYTES,
        }
    )
    with pytest.raises(ValidationAppError, match="Zip-Slip"):
        await read_and_validate_upload_zip(
            UploadFile(filename="slip.zip", file=io.BytesIO(slip_zip)),
            max_upload_bytes=1024 * 1024,
            max_uncompressed_bytes=10 * 1024 * 1024,
            max_compression_ratio=50.0,
            min_images=3,
            max_files=100,
        )

    # 4. Symlink inside archive
    sym_zip = make_zip_bytes(
        {
            "1.jpg": VALID_JPEG_BYTES,
            "2.jpg": VALID_JPEG_BYTES,
            "3.jpg": VALID_JPEG_BYTES,
        },
        symlink_name="secret_link.jpg",
    )
    with pytest.raises(ValidationAppError, match="Symbolic link"):
        await read_and_validate_upload_zip(
            UploadFile(filename="sym.zip", file=io.BytesIO(sym_zip)),
            max_upload_bytes=1024 * 1024,
            max_uncompressed_bytes=10 * 1024 * 1024,
            max_compression_ratio=50.0,
            min_images=3,
            max_files=100,
        )

    # 5. Fake JPEG magic bytes inside ZIP
    fake_img_zip = make_zip_bytes(
        {
            "1.jpg": b"#!/bin/sh\necho pwned\n" + b"x" * 32,
            "2.jpg": VALID_JPEG_BYTES,
            "3.jpg": VALID_JPEG_BYTES,
        }
    )
    with pytest.raises(ValidationAppError, match="JPEG magic-byte"):
        await read_and_validate_upload_zip(
            UploadFile(filename="badimg.zip", file=io.BytesIO(fake_img_zip)),
            max_upload_bytes=1024 * 1024,
            max_uncompressed_bytes=10 * 1024 * 1024,
            max_compression_ratio=50.0,
            min_images=3,
            max_files=100,
        )
