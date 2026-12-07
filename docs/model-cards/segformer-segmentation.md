# Model Card: Semantic Segmentation (`nvidia/segformer-b0-finetuned-ade-512-512`)

## 1. Model Identity & Provenance
- **Model Identifier:** `nvidia/segformer-b0-finetuned-ade-512-512`
- **Upstream Source:** NVIDIA SegFormer (`transformers==4.47.1` / ONNX Runtime)
- **License:** **NVIDIA Source Code License (Non-Commercial)** for upstream pretrained ADE20K/Cityscapes checkpoints.
  - *Commercial Caveat:* Pretrained checkpoints released under NVIDIA's non-commercial license (or trained on Cityscapes) are restricted to research/evaluation. For commercial production, fine-tune on user-owned or permissively licensed geospatial masks via `services/inference-cv/training/finetune.py --confirm-dataset-rights`.

## 2. Intended Use & Input Constraints
- **Intended Use:** Pixel-wise land-cover and corridor segmentation (`background`, `road`, `building`, `vegetation`, `water`, `vehicle`, `bare_ground`), returning per-class area ratios and a downsampled `32x32` integer class mask.
- **Input Limits:** `JPEG`, `PNG`, or `WebP` (`<= 15 MiB`, `32x32` to `4096x4096` px), ImageNet RGB normalized at `512x512` and bilinearly upsampled to native resolution.

## 3. Known Limitations & Failure Modes
- ADE20K street-level perspective priors degrade under nadir satellite/drone viewpoints without domain fine-tuning.
- Thin linear structures (`< 3 px` wide powerlines or lane markings) can fragment during `512x512` downsampling.

## 4. Evaluation Status
- Ground-truth evaluation script: `services/inference-cv/training/evaluate.py` (`evaluate_segmentation_masks`: `pixel_accuracy`, per-class `IoU`, and `mIoU`).
- **No production accuracy is claimed** from synthetic unit-test fixtures.
