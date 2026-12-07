"""Tests for dataset preparation, dataset-rights fine-tuning guard, and measured evaluation."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from training.evaluate import (
    evaluate_depth_maps,
    evaluate_detection_predictions,
    evaluate_segmentation_masks,
)
from training.finetune import (
    DatasetRightsNotConfirmedError,
    run_segmentation_finetune,
)
from training.prepare_dataset import (
    DatasetValidationError,
    prepare_detection_dataset,
    prepare_segmentation_dataset,
)


def test_dataset_prep_rejects_missing_labels_and_finetune_requires_rights(
    tmp_path: Path,
) -> None:
    # 1. Detection dataset missing a label file MUST fail (never fabricates labels)
    det_dir = tmp_path / "det_bad"
    (det_dir / "images").mkdir(parents=True)
    (det_dir / "labels").mkdir(parents=True)
    Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(det_dir / "images" / "a.png")

    with pytest.raises(DatasetValidationError, match="Missing ground-truth label"):
        prepare_detection_dataset(
            dataset_dir=det_dir,
            num_classes=3,
            output_manifest_path=tmp_path / "det_manifest.json",
        )

    # 2. Valid detection dataset succeeds
    (det_dir / "labels" / "a.txt").write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
    det_manifest = prepare_detection_dataset(
        dataset_dir=det_dir,
        num_classes=3,
        output_manifest_path=tmp_path / "det_manifest.json",
    )
    assert det_manifest["total_samples"] == 1

    # 3. Valid small segmentation dataset -> fine-tuning requires confirm_dataset_rights=True
    seg_dir = tmp_path / "seg_ds"
    (seg_dir / "images").mkdir(parents=True)
    (seg_dir / "masks").mkdir(parents=True)
    for i in range(4):
        rgb = np.full((64, 64, 3), i * 40, dtype=np.uint8)
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[16:48, 16:48] = 1
        Image.fromarray(rgb).save(seg_dir / "images" / f"s{i}.png")
        Image.fromarray(mask, mode="L").save(seg_dir / "masks" / f"s{i}.png")

    seg_manifest_path = tmp_path / "seg_manifest.json"
    prepare_segmentation_dataset(
        dataset_dir=seg_dir,
        num_classes=3,
        output_manifest_path=seg_manifest_path,
    )

    with pytest.raises(DatasetRightsNotConfirmedError):
        run_segmentation_finetune(
            manifest_path=seg_manifest_path,
            output_dir=tmp_path / "ft_out",
            model_version="seg-ft-0.1",
            confirm_dataset_rights=False,
        )

    export_meta = run_segmentation_finetune(
        manifest_path=seg_manifest_path,
        output_dir=tmp_path / "ft_out",
        model_version="seg-ft-0.1",
        confirm_dataset_rights=True,
        epochs=2,
        input_hw=(64, 64),
    )
    assert (tmp_path / "ft_out" / "segformer_b0.onnx").is_file()
    assert len(export_meta["measured_train_loss_per_epoch"]) == 2


def test_measured_evaluation_metrics_and_small_sample_warnings() -> None:
    # 1. Detection evaluation (exact match -> mAP50 = 1.0 + small sample warning)
    det_eval = evaluate_detection_predictions(
        predictions_per_image=[
            [{"class_id": 0, "confidence": 0.92, "bbox": [10.0, 10.0, 50.0, 50.0]}]
        ],
        ground_truth_per_image=[[{"class_id": 0, "bbox": [10.0, 10.0, 50.0, 50.0]}]],
        model_version="yolo11n-test",
    )
    assert det_eval["map50"] == 1.0
    assert det_eval["precision"] == 1.0
    assert det_eval["statistical_validity_warning"] is not None

    # 2. Segmentation evaluation
    gt_mask = np.array([[0, 1], [1, 2]], dtype=np.int32)
    pred_mask = np.array([[0, 1], [0, 2]], dtype=np.int32)
    seg_eval = evaluate_segmentation_masks(
        predicted_masks=[pred_mask],
        ground_truth_masks=[gt_mask],
        num_classes=3,
        model_version="seg-test",
    )
    assert seg_eval["pixel_accuracy"] == 0.75
    assert 0.0 < seg_eval["miou"] < 1.0

    # 3. Depth evaluation
    gt_d = np.array([[2.0, 4.0], [6.0, 8.0]], dtype=np.float32)
    pred_d = np.array([[2.0, 4.0], [6.0, 8.0]], dtype=np.float32)
    dep_eval = evaluate_depth_maps(
        predicted_depths=[pred_d],
        ground_truth_depths=[gt_d],
        model_version="depth-test",
    )
    assert dep_eval["abs_rel"] == 0.0
    assert dep_eval["rmse"] == 0.0
    assert dep_eval["delta_125"] == 1.0
