"""Generate tiny permitted synthetic sample assets in `samples/` for 3DGS & Vision demos."""

import argparse
import json
import struct
import zipfile
import zlib
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SAMPLES_DIR = ROOT_DIR / "samples"


def build_synthetic_png(width: int, height: int, *, seed_offset: int = 0) -> bytes:
    """Create a deterministic, valid RGB PNG using pure stdlib."""

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    rows: list[bytes] = []
    for y in range(height):
        row = bytearray([0])
        for x in range(width):
            # Subtle road-corridor stripes so CV & 3DGS previews are visually distinct
            if height * 0.6 <= y <= height and abs(x - width // 2) < width // 5:
                r, g, b = (75 + seed_offset * 12) % 255, 85, 105
            elif abs(x - width // 2) <= 2 and y > height // 2 and (y % 16) < 8:
                r, g, b = 250, 204, 21
            else:
                # Banded sky/building silhouettes compress cleanly (< 20 KB)
                r = (35 + (x // 8) * 6 + seed_offset * 15) % 255
                g = (95 + (y // 8) * 4) % 255
                b = (165 + seed_offset * 20) % 255
            row.extend((r, g, b))
        rows.append(bytes(row))
    idat = zlib.compress(b"".join(rows), level=9)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


def generate_all(output_dir: Path = SAMPLES_DIR) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    corridor_png = output_dir / "demo_corridor_frame.png"
    corridor_png.write_bytes(build_synthetic_png(256, 256, seed_offset=2))

    zip_path = output_dir / "demo_multiview_3dgs.zip"
    frames_meta = []
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx in range(4):
            fname = f"frame_{idx:03d}.png"
            zf.writestr(fname, build_synthetic_png(128, 128, seed_offset=idx))
            frames_meta.append(
                {
                    "file_path": fname,
                    "transform_matrix": [
                        [1.0, 0.0, 0.0, float(idx) * 0.4],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 2.5],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                }
            )
        transforms = {
            "camera_angle_x": 0.785398,
            "is_synthetic_demo": True,
            "frames": frames_meta,
        }
        zf.writestr("transforms.json", json.dumps(transforms, indent=2))

    return {"corridor_png": corridor_png, "multiview_zip": zip_path}


def verify_samples(output_dir: Path = SAMPLES_DIR) -> None:
    corridor_png = output_dir / "demo_corridor_frame.png"
    zip_path = output_dir / "demo_multiview_3dgs.zip"
    if not corridor_png.is_file() or corridor_png.stat().st_size > 200_000:
        raise RuntimeError(f"Invalid demo PNG at {corridor_png}")
    if not corridor_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"):
        raise RuntimeError("Corridor sample is not a valid PNG")
    if not zip_path.is_file() or zip_path.stat().st_size > 200_000:
        raise RuntimeError(f"Invalid demo ZIP at {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        if "transforms.json" not in names or len(names) < 5:
            raise RuntimeError(f"Unexpected ZIP entries in {zip_path}: {sorted(names)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate and verify demo sample assets.")
    parser.add_argument("--check", action="store_true", help="Verify existing samples cleanly.")
    args = parser.parse_args()
    if args.check:
        verify_samples()
        print("OK: samples/demo_corridor_frame.png & samples/demo_multiview_3dgs.zip verified.")
        return 0
    paths = generate_all()
    verify_samples()
    print(
        json.dumps(
            {k: {"path": str(v), "bytes": v.stat().st_size} for k, v in paths.items()},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
