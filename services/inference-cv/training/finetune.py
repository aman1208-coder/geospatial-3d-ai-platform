"""Repeatable local fine-tuning workflow with mandatory dataset-rights attestation.

Never downloads weights or datasets automatically; traces dataset & parent checkpoint hashes.
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from app.runtimes.base import normalize_imagenet_chw, sha256_file
from training.export_onnx import export_module_to_onnx


class DatasetRightsNotConfirmedError(PermissionError):
    """Raised when fine-tuning is invoked without explicit dataset rights confirmation."""


def run_segmentation_finetune(
    *,
    manifest_path: Path,
    output_dir: Path,
    model_version: str,
    confirm_dataset_rights: bool,
    base_checkpoint_path: Path | None = None,
    epochs: int = 2,
    learning_rate: float = 1e-3,
    input_hw: tuple[int, int] = (128, 128),
    seed: int = 42,
    device: str = "cpu",
) -> dict[str, Any]:
    if not confirm_dataset_rights:
        raise DatasetRightsNotConfirmedError(
            "Dataset ownership/license rights must be explicitly confirmed "
            "(`--confirm-dataset-rights`) before starting fine-tuning."
        )
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset manifest '{manifest_path}' does not exist.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("task") != "segment":
        raise ValueError("Manifest task must be 'segment' for segmentation fine-tuning.")

    dataset_root = Path(manifest["dataset_root"])
    num_classes = int(manifest["num_classes"])
    train_items = manifest["splits"]["train"]
    if not train_items:
        raise ValueError("Training split in manifest contains 0 samples.")

    torch.manual_seed(seed)
    np.random.seed(seed)

    parent_hash = "from_scratch_seeded"
    if base_checkpoint_path is not None:
        if not base_checkpoint_path.is_file():
            raise FileNotFoundError(f"Base checkpoint '{base_checkpoint_path}' not found.")
        parent_hash = sha256_file(base_checkpoint_path)

    # Lightweight FCN/SegFormer-compatible segmentation head for repeatable local fine-tuning
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 16, kernel_size=3, padding=1),
        torch.nn.BatchNorm2d(16),
        torch.nn.GELU(),
        torch.nn.Conv2d(16, num_classes, kernel_size=1),
    ).to(device)

    if base_checkpoint_path is not None:
        state = torch.load(base_checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(state)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    epoch_losses: list[float] = []

    model.train()
    for _epoch in range(max(1, epochs)):
        batch_losses: list[float] = []
        for item in train_items:
            img_path = dataset_root / item["image"]
            mask_path = dataset_root / item["mask"]
            with Image.open(img_path) as im, Image.open(mask_path) as mk:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
                mk_resized = mk.resize((input_hw[1], input_hw[0]), resample=Image.NEAREST)
                target = torch.from_numpy(np.asarray(mk_resized, dtype=np.int64)).unsqueeze(0)

            chw = torch.from_numpy(normalize_imagenet_chw(rgb, input_hw)).to(device)
            target = target.to(device)

            optimizer.zero_grad()
            logits = model(chw)
            loss = F.cross_entropy(logits, target, ignore_index=255)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.item()))

        epoch_losses.append(round(sum(batch_losses) / len(batch_losses), 6))

    output_dir.mkdir(parents=True, exist_ok=True)
    pt_out = output_dir / f"segformer_finetuned_{model_version}.pt"
    torch.save(model.state_dict(), pt_out)

    onnx_out = output_dir / "segformer_b0.onnx"
    export_meta = export_module_to_onnx(
        module=model.cpu(),
        dummy_input_shape=(1, 3, input_hw[0], input_hw[1]),
        output_onnx_path=onnx_out,
        model_id="segformer-custom-finetuned",
        model_version=model_version,
        task="segment",
        license_name="User-Owned Fine-Tuned Checkpoint",
        extra_metadata={
            "parent_weights_sha256": parent_hash,
            "dataset_fingerprint_sha256": manifest["dataset_fingerprint_sha256"],
            "train_samples": len(train_items),
            "epochs": epochs,
            "measured_train_loss_per_epoch": epoch_losses,
            "trained_at": datetime.now(UTC).isoformat(),
        },
    )
    return export_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune segmentation model on local dataset.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-version", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--confirm-dataset-rights", action="store_true")
    args = parser.parse_args()

    run_segmentation_finetune(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        model_version=args.model_version,
        confirm_dataset_rights=args.confirm_dataset_rights,
        epochs=args.epochs,
    )


if __name__ == "__main__":
    main()
