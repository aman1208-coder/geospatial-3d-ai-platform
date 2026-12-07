"""Versioned Model Registry with SHA-256 verification, CI gates, and optional MLflow tracking."""

import json
import logging
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from routing.models.lstm_forecaster import SegmentSpeedLSTMForecaster
from routing.models.pipeline import PipelineTrainingResult
from routing.models.xgboost_forecaster import SegmentEtaXGBoostForecaster
from routing.registry.gates import (
    PromotionGateReport,
    compute_file_sha256,
    evaluate_promotion_gates,
    verify_bundle_checksums,
)

logger = logging.getLogger(__name__)


@dataclass
class LoadedChampionBundle:
    bundle_version: str
    status: str
    is_synthetic_data: bool
    dataset_version: str
    code_version: str
    preprocessing_version: str
    horizon_minutes: int
    bucket_minutes: int
    lookback_steps: int
    seq_scaler_mean: np.ndarray
    seq_scaler_std: np.ndarray
    reference_quantiles: dict[str, list[float]]
    reference_stats: dict[str, dict[str, float]]
    lstm_model: SegmentSpeedLSTMForecaster
    xgb_model: SegmentEtaXGBoostForecaster
    manifest: dict[str, Any]


class ModelRegistryManager:
    """
    Manages immutable versioned LSTM+XGBoost bundles on disk (`staging | champion | rejected`)
    and optionally logs runs & metrics to MLflow.
    """

    def __init__(
        self,
        registry_dir: Path,
        *,
        mlflow_enabled: bool = False,
        mlflow_tracking_uri: str = "",
        mlflow_experiment_name: str = "phase4-predictive-smart-routing",
        device: str = "cpu",
    ) -> None:
        self.registry_dir = Path(registry_dir)
        self.versions_dir = self.registry_dir / "versions"
        self.index_path = self.registry_dir / "registry_index.json"
        self.mlflow_enabled = mlflow_enabled
        self.mlflow_tracking_uri = mlflow_tracking_uri
        self.mlflow_experiment_name = mlflow_experiment_name
        self.device = device
        self._cached_champion: LoadedChampionBundle | None = None

    def _read_index(self) -> dict[str, Any]:
        if not self.index_path.exists():
            return {"champion_version": None, "versions": []}
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    def _write_index(self, data: dict[str, Any]) -> None:
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.registry_dir / "registry_index.json.tmp"
        tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp_path.replace(self.index_path)

    def _try_log_mlflow(
        self,
        result: PipelineTrainingResult,
        bundle_version: str,
        gate_report: PromotionGateReport,
    ) -> str | None:
        if not self.mlflow_enabled:
            return None
        try:
            import mlflow

            uri = self.mlflow_tracking_uri or (self.registry_dir / "mlruns").resolve().as_uri()
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(self.mlflow_experiment_name)
            with mlflow.start_run(run_name=bundle_version) as run:
                mlflow.log_params(
                    {
                        "bundle_version": bundle_version,
                        "dataset_version": result.dataset_version,
                        "is_synthetic_data": result.is_synthetic_data,
                        "code_version": result.code_version,
                        "horizon_minutes": result.horizon_minutes,
                        "lookback_steps": result.lookback_steps,
                        "gate_passed": gate_report.passed,
                    }
                )
                lstm_t = result.lstm_metrics["test"]["lstm"]
                xgb_t = result.xgb_metrics["test"]["xgboost"]
                mlflow.log_metrics(
                    {
                        "test_lstm_mae": lstm_t["mae"],
                        "test_lstm_rmse": lstm_t["rmse"],
                        "test_lstm_r2": lstm_t["r2"],
                        "test_xgb_mae": xgb_t["mae"],
                        "test_xgb_rmse": xgb_t["rmse"],
                        "test_xgb_r2": xgb_t["r2"],
                    }
                )
                return str(run.info.run_id)
        except Exception as exc:
            logger.warning("MLflow tracking unavailable (%s); continuing with local registry.", exc)
            return None

    def register_and_gate(
        self,
        result: PipelineTrainingResult,
        *,
        auto_promote_on_pass: bool = True,
        min_relative_rmse_improvement: float = 0.01,
        max_single_predict_ms: float = 250.0,
        version_tag: str | None = None,
    ) -> tuple[dict[str, Any], PromotionGateReport]:
        """
        Save artifacts, compute SHA-256 digests, run CI validation gates, and optionally promote
        to `champion` ONLY if all 5 promotion gates pass.
        """
        ts_slug = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        short_uid = uuid.uuid4().hex[:6]
        bundle_version = version_tag or f"v-{ts_slug}-{short_uid}"
        bundle_dir = self.versions_dir / bundle_version
        bundle_dir.mkdir(parents=True, exist_ok=True)

        lstm_files = result.lstm_model.save(bundle_dir)
        xgb_files = result.xgb_model.save(bundle_dir)

        scaler_path = bundle_dir / "scaler.json"
        scaler_path.write_text(
            json.dumps(result.splits.scaler_artifact_dict(), indent=2),
            encoding="utf-8",
        )

        eval_path = bundle_dir / "evaluation_report.json"
        eval_path.write_text(
            json.dumps(result.evaluation_summary_dict(), indent=2),
            encoding="utf-8",
        )

        gate_report = evaluate_promotion_gates(
            result,
            min_relative_rmse_improvement=min_relative_rmse_improvement,
            max_single_predict_ms=max_single_predict_ms,
        )
        mlflow_run_id = self._try_log_mlflow(result, bundle_version, gate_report)

        if not gate_report.passed:
            status = "rejected"
        elif auto_promote_on_pass:
            status = "champion"
        else:
            status = "staging"

        tracked_files = [
            lstm_files["weights"].name,
            lstm_files["config"].name,
            xgb_files["weights"].name,
            xgb_files["config"].name,
            scaler_path.name,
            eval_path.name,
        ]
        checksums = {fname: compute_file_sha256(bundle_dir / fname) for fname in tracked_files}

        manifest: dict[str, Any] = {
            "bundle_version": bundle_version,
            "status": status,
            "created_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "code_version": result.code_version,
            "dataset_version": result.dataset_version,
            "is_synthetic_data": result.is_synthetic_data,
            "preprocessing_version": result.preprocessing_version,
            "horizon_minutes": result.horizon_minutes,
            "bucket_minutes": result.bucket_minutes,
            "lookback_steps": result.lookback_steps,
            "mlflow_run_id": mlflow_run_id,
            "artifact_sha256": checksums,
            "promotion_gate": gate_report.to_dict(),
            "test_metrics_summary": {
                "lstm_speed_kph": result.lstm_metrics["test"],
                "xgboost_eta_multiplier": result.xgb_metrics["test"],
            },
            "warning": result.warning,
        }
        (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        index = self._read_index()
        if status == "champion":
            prev_champ = index.get("champion_version")
            for entry in index["versions"]:
                if entry["bundle_version"] == prev_champ and entry["status"] == "champion":
                    entry["status"] = "archived"
            index["champion_version"] = bundle_version
            self._cached_champion = None

        index["versions"].append(
            {
                "bundle_version": bundle_version,
                "status": status,
                "created_at_utc": manifest["created_at_utc"],
                "dataset_version": result.dataset_version,
                "is_synthetic_data": result.is_synthetic_data,
                "gate_passed": gate_report.passed,
                "test_xgb_rmse": result.xgb_metrics["test"]["xgboost"]["rmse"],
                "test_lstm_rmse": result.lstm_metrics["test"]["lstm"]["rmse"],
            }
        )
        self._write_index(index)
        return manifest, gate_report

    def promote_staging_version(self, bundle_version: str) -> dict[str, Any]:
        """Explicitly promote a verified `staging` bundle to `champion`."""
        bundle_dir = self.versions_dir / bundle_version
        verify_bundle_checksums(bundle_dir)
        manifest_path = bundle_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not manifest.get("promotion_gate", {}).get("passed", False):
            raise ValueError(
                f"Cannot promote bundle '{bundle_version}': promotion CI gates failed."
            )

        manifest["status"] = "champion"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        index = self._read_index()
        for entry in index["versions"]:
            if entry["bundle_version"] == bundle_version:
                entry["status"] = "champion"
            elif entry["status"] == "champion":
                entry["status"] = "archived"
        index["champion_version"] = bundle_version
        self._write_index(index)
        self._cached_champion = None
        return manifest

    def list_registry_catalog(self) -> dict[str, Any]:
        return self._read_index()

    def load_champion_bundle(self) -> LoadedChampionBundle | None:
        index = self._read_index()
        champ_ver = index.get("champion_version")
        if not champ_ver:
            return None
        if self._cached_champion is not None and self._cached_champion.bundle_version == champ_ver:
            return self._cached_champion

        bundle_dir = self.versions_dir / champ_ver
        verify_bundle_checksums(bundle_dir)
        manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
        scaler_cfg = json.loads((bundle_dir / "scaler.json").read_text(encoding="utf-8"))

        lstm_model = SegmentSpeedLSTMForecaster.load(bundle_dir, device=self.device)
        xgb_model = SegmentEtaXGBoostForecaster.load(bundle_dir)

        loaded = LoadedChampionBundle(
            bundle_version=champ_ver,
            status=str(manifest["status"]),
            is_synthetic_data=bool(manifest["is_synthetic_data"]),
            dataset_version=str(manifest["dataset_version"]),
            code_version=str(manifest["code_version"]),
            preprocessing_version=str(manifest["preprocessing_version"]),
            horizon_minutes=int(manifest["horizon_minutes"]),
            bucket_minutes=int(manifest["bucket_minutes"]),
            lookback_steps=int(manifest["lookback_steps"]),
            seq_scaler_mean=np.asarray(scaler_cfg["seq_scaler_mean"], dtype=np.float32),
            seq_scaler_std=np.asarray(scaler_cfg["seq_scaler_std"], dtype=np.float32),
            reference_quantiles=dict(scaler_cfg["reference_quantiles"]),
            reference_stats=dict(scaler_cfg["reference_stats"]),
            lstm_model=lstm_model,
            xgb_model=xgb_model,
            manifest=manifest,
        )
        self._cached_champion = loaded
        return loaded
