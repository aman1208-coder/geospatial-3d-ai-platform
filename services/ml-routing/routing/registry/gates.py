"""Automated Model CI/CD validation gates blocking degraded or leaky models from promotion."""

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from routing.data.preprocessing import TemporalLeakageError, verify_zero_temporal_leakage
from routing.models.pipeline import PipelineTrainingResult


@dataclass(frozen=True)
class GateCheckItem:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class PromotionGateReport:
    passed: bool
    min_relative_rmse_improvement: float
    max_single_predict_ms: float
    measured_single_predict_ms: float
    checks: list[GateCheckItem]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "min_relative_rmse_improvement": self.min_relative_rmse_improvement,
            "max_single_predict_ms": self.max_single_predict_ms,
            "measured_single_predict_ms": round(self.measured_single_predict_ms, 3),
            "checks": [asdict(c) for c in self.checks],
        }


def compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate_promotion_gates(
    result: PipelineTrainingResult,
    *,
    min_relative_rmse_improvement: float = 0.01,
    max_single_predict_ms: float = 250.0,
) -> PromotionGateReport:
    """
    Evaluate 5 deterministic CI/CD release gates on time-ordered holdout (`test`) metrics:
      1. Zero temporal leakage across Train / Val / Test (with 15m embargo)
      2. LSTM holdout RMSE beats naive persistence baseline by >= min_relative_rmse_improvement
      3. XGBoost holdout RMSE beats naive persistence baseline by >= min_relative_rmse_improvement
      4. Finite, domain-bounded single-sample inference smoke test
      5. Single-sample inference latency within budget
    """
    checks: list[GateCheckItem] = []

    # Gate 1: Zero temporal leakage
    try:
        verify_zero_temporal_leakage(result.splits.train, result.splits.val, result.splits.test)
        checks.append(
            GateCheckItem(
                name="zero_temporal_leakage",
                passed=True,
                detail=(
                    "Verified max(train.target_ts) < min(val.issue_ts) "
                    "and max(val.target_ts) < min(test.issue_ts)."
                ),
            )
        )
    except TemporalLeakageError as exc:
        checks.append(GateCheckItem(name="zero_temporal_leakage", passed=False, detail=str(exc)))

    # Gate 2: LSTM holdout RMSE vs persistence baseline
    lstm_test = result.lstm_metrics["test"]["lstm"]
    lstm_pers = result.lstm_metrics["test"]["persistence_baseline"]
    req_lstm_rmse = lstm_pers["rmse"] * (1.0 - min_relative_rmse_improvement)
    lstm_ok = (lstm_test["rmse"] <= req_lstm_rmse) and (lstm_test["r2"] > lstm_pers["r2"])
    checks.append(
        GateCheckItem(
            name="lstm_beats_persistence_baseline",
            passed=bool(lstm_ok),
            detail=(
                f"LSTM test RMSE={lstm_test['rmse']:.4f} (req <={req_lstm_rmse:.4f}, "
                f"persist={lstm_pers['rmse']:.4f}), "
                f"R2={lstm_test['r2']:.4f} vs {lstm_pers['r2']:.4f}."
            ),
        )
    )

    # Gate 3: XGBoost holdout RMSE vs persistence baseline
    xgb_test = result.xgb_metrics["test"]["xgboost"]
    xgb_pers = result.xgb_metrics["test"]["persistence_baseline"]
    req_xgb_rmse = xgb_pers["rmse"] * (1.0 - min_relative_rmse_improvement)
    xgb_ok = (xgb_test["rmse"] <= req_xgb_rmse) and (xgb_test["r2"] > xgb_pers["r2"])
    checks.append(
        GateCheckItem(
            name="xgboost_beats_persistence_baseline",
            passed=bool(xgb_ok),
            detail=(
                f"XGBoost test RMSE={xgb_test['rmse']:.4f} (req <={req_xgb_rmse:.4f}, "
                f"persist={xgb_pers['rmse']:.4f}), "
                f"R2={xgb_test['r2']:.4f} vs {xgb_pers['r2']:.4f}."
            ),
        )
    )

    # Gate 4 & 5: Finite smoke test & single-sample latency budget
    sample_seq = result.splits.test.X_seq_scaled[:1]
    sample_last = result.splits.test.baseline_persist_speed[:1]
    sample_row = result.splits.test.tabular_df.iloc[:1].copy()

    t0 = time.perf_counter()
    pred_speed = result.lstm_model.predict(sample_seq, sample_last)
    sample_row["lstm_pred_speed_kph"] = pred_speed
    ff = float(sample_row["free_flow_speed_kph"].iloc[0])
    sample_row["lstm_implied_eta_multiplier"] = float(
        np.clip(ff / max(float(pred_speed[0]), 2.0), 0.5, 10.0)
    )
    pred_eta = result.xgb_model.predict(sample_row)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    finite_ok = (
        np.isfinite(pred_speed).all()
        and np.isfinite(pred_eta).all()
        and (1.0 <= float(pred_speed[0]) <= 180.0)
        and (0.5 <= float(pred_eta[0]) <= 10.0)
    )
    checks.append(
        GateCheckItem(
            name="finite_bounded_inference_smoke",
            passed=bool(finite_ok),
            detail=(
                f"Smoke outputs speed_kph={float(pred_speed[0]):.2f}, "
                f"eta_mult={float(pred_eta[0]):.3f}."
            ),
        )
    )

    latency_ok = latency_ms <= max_single_predict_ms
    checks.append(
        GateCheckItem(
            name="single_inference_latency_budget",
            passed=bool(latency_ok),
            detail=(
                f"Single-sample 2-stage inference took {latency_ms:.2f} ms "
                f"(budget <={max_single_predict_ms:.1f} ms)."
            ),
        )
    )

    return PromotionGateReport(
        passed=all(c.passed for c in checks),
        min_relative_rmse_improvement=min_relative_rmse_improvement,
        max_single_predict_ms=max_single_predict_ms,
        measured_single_predict_ms=latency_ms,
        checks=checks,
    )


def verify_bundle_checksums(bundle_dir: Path) -> None:
    """Verify every artifact file inside a registered bundle matches its recorded SHA-256 digest."""
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Bundle manifest missing at {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checksums: dict[str, str] = manifest.get("artifact_sha256", {})
    if not checksums:
        raise ValueError(f"Bundle manifest at {manifest_path} contains no artifact checksums.")

    for rel_name, expected_sha in checksums.items():
        fpath = bundle_dir / rel_name
        if not fpath.exists():
            raise FileNotFoundError(f"Registered artifact '{rel_name}' missing in {bundle_dir}")
        actual_sha = compute_file_sha256(fpath)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Artifact SHA-256 mismatch for '{rel_name}': "
                f"expected {expected_sha}, got {actual_sha}"
            )
