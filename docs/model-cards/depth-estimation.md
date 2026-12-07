# Model Card: Monocular Depth Estimation (`depth-anything/Depth-Anything-V2-Small-hf`)

## 1. Model Identity & Provenance
- **Model Identifier:** `depth-anything/Depth-Anything-V2-Small-hf`
- **Upstream Source:** Depth Anything V2 Small (`transformers==4.47.1` / ONNX Runtime)
- **License:** **Apache-2.0** *(Note: Only the `Small` variant of Depth Anything V2 is Apache-2.0; `Base`/`Large`/`Giant` checkpoints inherit `CC-BY-NC-4.0` restrictions and are intentionally excluded).*

## 2. Intended Use & Input Constraints
- **Intended Use:** Single-image relative inverse depth estimation for scene layout analysis and obstacle clearance cues, returning summary statistics (`min`, `max`, `mean`, `median`, `p95`), a `16x16` spatial grid, and an optional Inferno colormap PNG preview.
- **Input Limits:** `JPEG`, `PNG`, or `WebP` (`<= 15 MiB`, `32x32` to `4096x4096` px), ImageNet normalized at `518x518`.

## 3. Known Limitations & Failure Modes
- Outputs **scale-ambiguous relative inverse depth**, not calibrated metric meters, unless calibrated against known ground-control points, LiDAR, or Phase 2 3DGS camera poses.
- Specular water surfaces, glass facades, and featureless sky regions exhibit elevated depth uncertainty.

## 4. Evaluation Status
- Ground-truth evaluation script: `services/inference-cv/training/evaluate.py` (`evaluate_depth_maps`: `AbsRel`, `RMSE`, `delta < 1.25`).
- **No production accuracy is claimed** from synthetic unit-test fixtures.
