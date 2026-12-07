"""Repeatable dataset validation and deterministic split manifest generator.

Strictly validates user-provided annotations and images; NEVER fabricates synthetic labels.
"""

import argparse
import hashlib
import json
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from app.runtimes.base import sha256_file

SUPPORTED_IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


class DatasetValidationError(ValueError):
    """Raised when dataset images or ground-truth annotations fail schema/bounds checks."""


def prepare_detection_dataset(
    *,
    dataset_dir: Path,
    num_classes: int,
    output_manifest_path: Path,
    seed: int = 42,
    val_ratio: float = 0.2,
) -> dict[str, Any]:
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise DatasetValidationError(
            f"Expected '{images_dir}' and '{labels_dir}' directories to exist."
        )

    img_files = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMG_EXTS
    )
    if not img_files:
        raise DatasetValidationError(f"No valid images found in '{images_dir}'.")

    records: list[dict[str, Any]] = []
    class_histogram: dict[int, int] = {cid: 0 for cid in range(num_classes)}

    for img_path in img_files:
        label_path = labels_dir / f"{img_path.stem}.txt"
        if not label_path.is_file():
            raise DatasetValidationError(
                f"Missing ground-truth label file '{label_path.name}' for '{img_path.name}'. "
                "Labels are never fabricated automatically."
            )

        with Image.open(img_path) as im:
            im.verify()
        with Image.open(img_path) as im2:
            width, height = im2.size

        boxes_count = 0
        raw_lines = [
            ln.strip() for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        for line_no, line in enumerate(raw_lines, start=1):
            parts = line.split()
            if len(parts) != 5:
                raise DatasetValidationError(
                    f"{label_path.name}:{line_no} must have 5 fields (cls cx cy w h)."
                )
            cls_id = int(parts[0])
            cx, cy, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
            if not (0 <= cls_id < num_classes):
                raise DatasetValidationError(
                    f"{label_path.name}:{line_no} class_id {cls_id} out of [0, {num_classes - 1}]."
                )
            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                raise DatasetValidationError(
                    f"{label_path.name}:{line_no} normalized box coordinates out of [0, 1] bounds."
                )
            class_histogram[cls_id] += 1
            boxes_count += 1

        records.append(
            {
                "image": str(img_path.relative_to(dataset_dir)).replace("\\", "/"),
                "label": str(label_path.relative_to(dataset_dir)).replace("\\", "/"),
                "width": width,
                "height": height,
                "image_sha256": sha256_file(img_path),
                "label_sha256": sha256_file(label_path),
                "num_boxes": boxes_count,
            }
        )

    return _write_split_manifest(
        task="detect",
        dataset_dir=dataset_dir,
        num_classes=num_classes,
        records=records,
        class_histogram=class_histogram,
        output_manifest_path=output_manifest_path,
        seed=seed,
        val_ratio=val_ratio,
    )


def prepare_segmentation_dataset(
    *,
    dataset_dir: Path,
    num_classes: int,
    output_manifest_path: Path,
    ignore_index: int = 255,
    seed: int = 42,
    val_ratio: float = 0.2,
) -> dict[str, Any]:
    images_dir = dataset_dir / "images"
    masks_dir = dataset_dir / "masks"
    if not images_dir.is_dir() or not masks_dir.is_dir():
        raise DatasetValidationError(
            f"Expected '{images_dir}' and '{masks_dir}' directories to exist."
        )

    img_files = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMG_EXTS
    )
    if not img_files:
        raise DatasetValidationError(f"No valid images found in '{images_dir}'.")

    records: list[dict[str, Any]] = []
    class_histogram: dict[int, int] = {cid: 0 for cid in range(num_classes)}

    for img_path in img_files:
        mask_path = masks_dir / f"{img_path.stem}.png"
        if not mask_path.is_file():
            raise DatasetValidationError(
                f"Missing segmentation mask '{mask_path.name}' for '{img_path.name}'."
            )

        with Image.open(img_path) as im, Image.open(mask_path) as mk:
            width, height = im.size
            if mk.size != (width, height):
                raise DatasetValidationError(
                    f"Mask '{mask_path.name}' size {mk.size} != image size {(width, height)}."
                )
            mask_arr = np.asarray(mk)
            if mask_arr.ndim != 2:
                raise DatasetValidationError(
                    f"Mask '{mask_path.name}' must be single-channel integer class IDs."
                )
            uniq = set(np.unique(mask_arr).tolist())
            invalid_ids = {
                int(v) for v in uniq if v != ignore_index and not (0 <= int(v) < num_classes)
            }
            if invalid_ids:
                raise DatasetValidationError(
                    f"Mask '{mask_path.name}' contains invalid class IDs: {sorted(invalid_ids)}."
                )
            for cid in range(num_classes):
                class_histogram[cid] += int(np.sum(mask_arr == cid))

        records.append(
            {
                "image": str(img_path.relative_to(dataset_dir)).replace("\\", "/"),
                "mask": str(mask_path.relative_to(dataset_dir)).replace("\\", "/"),
                "width": width,
                "height": height,
                "image_sha256": sha256_file(img_path),
                "mask_sha256": sha256_file(mask_path),
            }
        )

    return _write_split_manifest(
        task="segment",
        dataset_dir=dataset_dir,
        num_classes=num_classes,
        records=records,
        class_histogram=class_histogram,
        output_manifest_path=output_manifest_path,
        seed=seed,
        val_ratio=val_ratio,
    )


def _write_split_manifest(
    *,
    task: str,
    dataset_dir: Path,
    num_classes: int,
    records: list[dict[str, Any]],
    class_histogram: dict[int, int],
    output_manifest_path: Path,
    seed: int,
    val_ratio: float,
) -> dict[str, Any]:
    rng = random.Random(seed)
    shuffled = list(records)
    rng.shuffle(shuffled)

    val_count = max(1, int(round(len(shuffled) * val_ratio))) if len(shuffled) >= 2 else 0
    val_items = shuffled[:val_count]
    train_items = shuffled[val_count:]

    fingerprint = hashlib.sha256(json.dumps(records, sort_keys=True).encode("utf-8")).hexdigest()

    manifest: dict[str, Any] = {
        "schema_version": "1.0.0",
        "task": task,
        "dataset_root": str(dataset_dir.resolve()),
        "num_classes": num_classes,
        "seed": seed,
        "total_samples": len(records),
        "train_count": len(train_items),
        "val_count": len(val_items),
        "class_histogram": {str(k): v for k, v in class_histogram.items()},
        "dataset_fingerprint_sha256": fingerprint,
        "created_at": datetime.now(UTC).isoformat(),
        "splits": {"train": train_items, "val": val_items},
    }
    output_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    output_manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and split CV training dataset.")
    parser.add_argument("--task", choices=["detect", "segment"], required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--num-classes", type=int, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.task == "detect":
        prepare_detection_dataset(
            dataset_dir=args.dataset_dir,
            num_classes=args.num_classes,
            output_manifest_path=args.output_manifest,
            seed=args.seed,
        )
    else:
        prepare_segmentation_dataset(
            dataset_dir=args.dataset_dir,
            num_classes=args.num_classes,
            output_manifest_path=args.output_manifest,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
