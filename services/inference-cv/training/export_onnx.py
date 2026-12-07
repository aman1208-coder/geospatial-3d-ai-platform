"""ONNX export and verification helper writing SHA-256 versioned model manifests."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

from app.runtimes.base import sha256_file


def export_module_to_onnx(
    *,
    module: torch.nn.Module,
    dummy_input_shape: tuple[int, int, int, int],
    output_onnx_path: Path,
    model_id: str,
    model_version: str,
    task: str,
    license_name: str,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    module.eval()
    output_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(dummy_input_shape, dtype=torch.float32)

    torch.onnx.export(
        module,
        (dummy,),
        str(output_onnx_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    # Verify exported ONNX graph loads and executes cleanly in ONNX Runtime
    sess = ort.InferenceSession(str(output_onnx_path), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"input": np.zeros(dummy_input_shape, dtype=np.float32)})
    if not out:
        raise RuntimeError("ONNX verification produced no output tensors.")

    onnx_hash = sha256_file(output_onnx_path)
    manifest: dict[str, Any] = {
        "model_id": model_id,
        "model_version": model_version,
        "task": task,
        "license": license_name,
        "onnx_filename": output_onnx_path.name,
        "weights_sha256": onnx_hash,
        "input_shape": list(dummy_input_shape),
        "output_shape": list(out[0].shape),
        "exported_at": datetime.now(UTC).isoformat(),
        **(extra_metadata or {}),
    }
    manifest_path = output_onnx_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
