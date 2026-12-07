"""Measured-only ground-truth evaluation metrics for Detection, Segmentation, and Depth.

Never claims production accuracy on small splits; always stamps exact sample count `num_samples`.
"""

from datetime import UTC, datetime
from typing import Any

import numpy as np

SMALL_SAMPLE_THRESHOLD = 100


def _sample_warning(n: int) -> str | None:
    if n < SMALL_SAMPLE_THRESHOLD:
        return (
            f"Evaluated on {n} samples (< {SMALL_SAMPLE_THRESHOLD}): sanity/pipeline "
            "measurement only. Do NOT claim production generalization from this split."
        )
    return None


def compute_box_iou(box_a: list[float], box_b: list[float]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def evaluate_detection_predictions(
    *,
    predictions_per_image: list[list[dict[str, Any]]],
    ground_truth_per_image: list[list[dict[str, Any]]],
    model_version: str,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Computes measured precision, recall, F1, and AP@0.50 across ground-truth boxes.

    Each pred dict: {"class_id": int, "confidence": float, "bbox": [x1, y1, x2, y2]}
    Each gt dict:   {"class_id": int, "bbox": [x1, y1, x2, y2]}
    """
    if len(predictions_per_image) != len(ground_truth_per_image):
        raise ValueError("Prediction and ground-truth image lists must have equal length.")

    num_images = len(ground_truth_per_image)
    all_classes: set[int] = set()
    for gts in ground_truth_per_image:
        for g in gts:
            all_classes.add(int(g["class_id"]))
    for preds in predictions_per_image:
        for p in preds:
            all_classes.add(int(p["class_id"]))

    ap_by_class: dict[str, float] = {}
    total_tp = 0
    total_fp = 0
    total_gt = 0

    for cid in sorted(all_classes):
        cls_gt_by_img: dict[int, list[list[float]]] = {}
        cls_gt_count = 0
        scored_preds: list[tuple[float, int, list[float]]] = []

        for img_idx in range(num_images):
            gts = [
                list(g["bbox"])
                for g in ground_truth_per_image[img_idx]
                if int(g["class_id"]) == cid
            ]
            cls_gt_by_img[img_idx] = gts
            cls_gt_count += len(gts)

            for p in predictions_per_image[img_idx]:
                if int(p["class_id"]) == cid:
                    scored_preds.append((float(p["confidence"]), img_idx, list(p["bbox"])))

        scored_preds.sort(key=lambda x: x[0], reverse=True)
        matched: dict[int, set[int]] = {i: set() for i in range(num_images)}
        tps: list[int] = []
        fps: list[int] = []

        for _conf, img_idx, p_box in scored_preds:
            candidates = cls_gt_by_img[img_idx]
            best_iou = 0.0
            best_gt_idx = -1
            for gt_idx, g_box in enumerate(candidates):
                if gt_idx in matched[img_idx]:
                    continue
                iou = compute_box_iou(p_box, g_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx

            if best_iou >= iou_threshold and best_gt_idx >= 0:
                matched[img_idx].add(best_gt_idx)
                tps.append(1)
                fps.append(0)
            else:
                tps.append(0)
                fps.append(1)

        total_tp += sum(tps)
        total_fp += sum(fps)
        total_gt += cls_gt_count

        if cls_gt_count == 0:
            continue

        cum_tp = np.cumsum(tps, dtype=np.float64)
        cum_fp = np.cumsum(fps, dtype=np.float64)
        recalls = cum_tp / float(cls_gt_count)
        precisions = cum_tp / np.maximum(1e-9, cum_tp + cum_fp)

        mrec = np.concatenate(([0.0], recalls, [1.0]))
        mpre = np.concatenate(([0.0], precisions, [0.0]))
        for i in range(len(mpre) - 1, 0, -1):
            mpre[i - 1] = max(mpre[i - 1], mpre[i])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
        ap_by_class[str(cid)] = round(ap, 5)

    precision = round(total_tp / max(1, total_tp + total_fp), 5)
    recall = round(total_tp / max(1, total_gt), 5)
    f1 = (
        round((2.0 * precision * recall) / (precision + recall), 5)
        if (precision + recall) > 0
        else 0.0
    )
    map50 = round(sum(ap_by_class.values()) / len(ap_by_class), 5) if ap_by_class else 0.0

    return {
        "task": "detect",
        "model_version": model_version,
        "num_samples": num_images,
        "iou_threshold": iou_threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "map50": map50,
        "ap50_per_class": ap_by_class,
        "evaluated_at": datetime.now(UTC).isoformat(),
        "statistical_validity_warning": _sample_warning(num_images),
    }


def evaluate_segmentation_masks(
    *,
    predicted_masks: list[np.ndarray],
    ground_truth_masks: list[np.ndarray],
    num_classes: int,
    model_version: str,
    ignore_index: int = 255,
) -> dict[str, Any]:
    if len(predicted_masks) != len(ground_truth_masks) or not predicted_masks:
        raise ValueError(
            "Predicted and ground-truth mask lists must be non-empty and equal length."
        )

    conf_mat = np.zeros((num_classes, num_classes), dtype=np.int64)
    for pred, gt in zip(predicted_masks, ground_truth_masks, strict=True):
        if pred.shape != gt.shape:
            raise ValueError(f"Predicted mask shape {pred.shape} != ground-truth {gt.shape}.")
        valid = (gt != ignore_index) & (gt >= 0) & (gt < num_classes)
        p_flat = np.clip(pred[valid].astype(np.int64), 0, num_classes - 1)
        g_flat = gt[valid].astype(np.int64)
        idx = g_flat * num_classes + p_flat
        conf_mat += np.bincount(idx, minlength=num_classes * num_classes).reshape(
            num_classes, num_classes
        )

    tp = np.diag(conf_mat)
    fp = conf_mat.sum(axis=0) - tp
    fn = conf_mat.sum(axis=1) - tp
    denom = tp + fp + fn

    iou_per_class: dict[str, float] = {}
    valid_ious: list[float] = []
    for cid in range(num_classes):
        if denom[cid] > 0:
            val = float(tp[cid] / denom[cid])
            iou_per_class[str(cid)] = round(val, 5)
            valid_ious.append(val)

    total_px = int(conf_mat.sum())
    pixel_acc = round(float(tp.sum()) / max(1, total_px), 5)
    miou = round(sum(valid_ious) / len(valid_ious), 5) if valid_ious else 0.0

    return {
        "task": "segment",
        "model_version": model_version,
        "num_samples": len(predicted_masks),
        "pixel_accuracy": pixel_acc,
        "miou": miou,
        "iou_per_class": iou_per_class,
        "evaluated_at": datetime.now(UTC).isoformat(),
        "statistical_validity_warning": _sample_warning(len(predicted_masks)),
    }


def evaluate_depth_maps(
    *,
    predicted_depths: list[np.ndarray],
    ground_truth_depths: list[np.ndarray],
    model_version: str,
) -> dict[str, Any]:
    if len(predicted_depths) != len(ground_truth_depths) or not predicted_depths:
        raise ValueError(
            "Predicted and ground-truth depth lists must be non-empty and equal length."
        )

    abs_rels: list[float] = []
    rmses: list[float] = []
    delta1s: list[float] = []

    for pred, gt in zip(predicted_depths, ground_truth_depths, strict=True):
        if pred.shape != gt.shape:
            raise ValueError("Predicted and ground-truth depth maps must share identical shape.")
        valid = gt > 1e-6
        if not np.any(valid):
            raise ValueError("Ground-truth depth map has no positive valid pixels.")
        p = np.maximum(1e-6, pred[valid].astype(np.float64))
        g = gt[valid].astype(np.float64)

        abs_rels.append(float(np.mean(np.abs(g - p) / g)))
        rmses.append(float(np.sqrt(np.mean((g - p) ** 2))))
        ratio = np.maximum(p / g, g / p)
        delta1s.append(float(np.mean(ratio < 1.25)))

    n = len(predicted_depths)
    return {
        "task": "depth",
        "model_version": model_version,
        "num_samples": n,
        "abs_rel": round(sum(abs_rels) / n, 5),
        "rmse": round(sum(rmses) / n, 5),
        "delta_125": round(sum(delta1s) / n, 5),
        "evaluated_at": datetime.now(UTC).isoformat(),
        "statistical_validity_warning": _sample_warning(n),
    }
