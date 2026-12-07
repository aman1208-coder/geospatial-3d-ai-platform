"""Magic-byte MIME verification, byte-size bounds, and Pillow decompression-bomb checks."""

import hashlib
import io
from dataclasses import dataclass

import numpy as np
from fastapi import UploadFile
from PIL import Image, UnidentifiedImageError

from app.core.exceptions import ImageTooLargeError, InvalidImageError

JPEG_MAGIC = b"\xff\xd8\xff"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@dataclass(frozen=True)
class ValidatedImage:
    rgb: np.ndarray  # uint8, shape (H, W, 3)
    width: int
    height: int
    mime_type: str
    size_bytes: int
    sha256: str


def detect_magic_mime(raw: bytes) -> str:
    if raw.startswith(JPEG_MAGIC):
        return "image/jpeg"
    if raw.startswith(PNG_MAGIC):
        return "image/png"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    raise InvalidImageError(
        "Unsupported image format. Only valid JPEG, PNG, or WebP images are accepted."
    )


async def read_and_validate_image(
    upload: UploadFile,
    *,
    max_bytes: int,
    min_dim: int,
    max_dim: int,
    max_pixels: int,
) -> ValidatedImage:
    hasher = hashlib.sha256()
    buf = bytearray()
    chunk_size = 64 * 1024

    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        if len(buf) + len(chunk) > max_bytes:
            raise ImageTooLargeError(
                f"Uploaded image exceeds maximum size limit of {max_bytes} bytes."
            )
        buf.extend(chunk)
        hasher.update(chunk)

    raw_bytes = bytes(buf)
    if len(raw_bytes) < 16:
        raise InvalidImageError("Uploaded image payload is empty or truncated.")

    mime_type = detect_magic_mime(raw_bytes)
    Image.MAX_IMAGE_PIXELS = max_pixels

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe_img:
            probe_img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            width, height = img.size
            if width < min_dim or height < min_dim:
                raise InvalidImageError(
                    f"Image dimensions ({width}x{height}) are smaller than minimum "
                    f"{min_dim}x{min_dim}."
                )
            if width > max_dim or height > max_dim or (width * height) > max_pixels:
                raise InvalidImageError(
                    f"Image dimensions ({width}x{height}) exceed maximum allowed "
                    f"{max_dim}x{max_dim}."
                )
            rgb_img = img.convert("RGB")
            rgb_array = np.asarray(rgb_img, dtype=np.uint8)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as exc:
        if isinstance(exc, InvalidImageError):
            raise
        raise InvalidImageError(f"Corrupt or unsafe image stream: {exc}") from exc

    return ValidatedImage(
        rgb=rgb_array,
        width=width,
        height=height,
        mime_type=mime_type,
        size_bytes=len(raw_bytes),
        sha256=hasher.hexdigest(),
    )
