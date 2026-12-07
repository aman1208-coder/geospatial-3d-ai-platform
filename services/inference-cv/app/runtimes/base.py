"""Shared image preprocessing, letterbox geometry unprojection, and NumPy NMS utilities."""

import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

SYNTHETIC_DEV_WARNING = (
    "SYNTHETIC DEV RUNTIME: Pretrained weights were not mounted in MODEL_CACHE_DIR "
    "(auto-download disabled). Executed deterministic untrained fallback graph for "
    "interface/pipeline verification only—do NOT interpret as real model accuracy."
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        while chunk := fp.read(128 * 1024):
            h.update(chunk)
    return h.hexdigest()


def load_class_taxonomy(config_path: str) -> dict[str, list[str]]:
    p = Path(config_path)
    if p.is_file():
        data: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
        return {
            "detection_classes": [str(x) for x in data.get("detection_classes", [])],
            "segmentation_classes": [str(x) for x in data.get("segmentation_classes", [])],
        }
    return {
        "detection_classes": ["vehicle", "person", "building", "obstacle"],
        "segmentation_classes": ["background", "road", "building", "vegetation", "water"],
    }


def letterbox_rgb(
    rgb: np.ndarray, target_hw: tuple[int, int] = (640, 640)
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resizes RGB image with aspect-ratio preserving padding; returns CHW float32 [0,1]."""
    orig_h, orig_w = rgb.shape[:2]
    target_h, target_w = target_hw
    scale = min(target_w / orig_w, target_h / orig_h)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w = target_w - new_w
    pad_h = target_h - new_h
    left = pad_w // 2
    top = pad_h // 2

    canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = resized
    chw = np.transpose(canvas.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
    return chw, scale, (left, top)


def normalize_imagenet_chw(rgb: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    resized = (
        cv2.resize(rgb, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_LINEAR).astype(
            np.float32
        )
        / 255.0
    )
    norm = (resized - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)


def nms_boxes_numpy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter + 1e-6
        iou = inter / union
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    return keep
