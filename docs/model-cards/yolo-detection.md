# Model Card: Object Detection (`yolo11n`)

## 1. Model Identity & Provenance
- **Model Identifier:** `yolo11n` (`yolo11n.onnx` / `yolo11n.pt`)
- **Upstream Source:** Ultralytics YOLO11 (`ultralytics==8.3.40`)
- **Runtime Backends:** ONNX Runtime (`CUDAExecutionProvider` / `CPUExecutionProvider`) primary; PyTorch local `.pt` secondary.
- **License:** **AGPL-3.0** (upstream Ultralytics license).
  - *Compliance Caveat:* Deploying AGPL-3.0 weights or code in a proprietary hosted SaaS triggers network copyleft obligations unless an Ultralytics Enterprise license is held or the checkpoint is swapped for an Apache-2.0/MIT ONNX detector (such as RT-DETR) via `YOLO_ONNX_FILENAME`.

## 2. Intended Use & Input Constraints
- **Intended Use:** Bounding-box detection of street/aerial geospatial entities configured in `services/inference-cv/configs/classes.example.json` (`vehicle`, `person`, `building`, `road_infrastructure`, `aircraft`, `vessel`, `obstacle`).
- **Input Limits:** `JPEG`, `PNG`, or `WebP` (`<= 15 MiB`, `32x32` to `4096x4096` px). Preprocessed via aspect-ratio preserving `640x640` letterbox resize (`pad=114`, RGB `[0, 1]`).
- **Version Traceability:** Every prediction embeds `model_trace.weights_sha256` and `model_trace.preprocessing_hash`.

## 3. Known Limitations & Failure Modes
- Small objects occupying `< 12x12` pixels in high-altitude nadir orthophotos suffer high false-negative rates at `640x640` input resolution without tiled inference or aerial fine-tuning.
- **Local Dev Fallback:** When `yolo11n.onnx` / `yolo11n.pt` is not mounted in `MODEL_CACHE_DIR` (automatic weight downloads are disabled), `ALLOW_SYNTHETIC_WEIGHTS_FALLBACK=true` activates an untrained seeded conv graph (`is_mock=true`, `weights_source="synthetic_untrained_dev"`) strictly for API contract testing.

## 4. Evaluation Status
- Ground-truth evaluation script: `services/inference-cv/training/evaluate.py` (`evaluate_detection_predictions`: Precision, Recall, F1, `mAP@0.50`).
- **No production accuracy is claimed** until evaluated on an authorized, domain-representative validation split (`N >= 100` labeled scenes).
