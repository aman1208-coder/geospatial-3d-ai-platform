"""End-to-end two-stage training & holdout evaluation pipeline (Baselines vs LSTM vs XGBoost)."""

import subprocess
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np

from routing import __version__
from routing.data.preprocessing import PreparedTimeSplits, SplitPartition
from routing.data.schema import SYNTHETIC_DATA_WARNING
from routing.models.baselines import (
    HistoricalSegmentHourBaseline,
    RegressionMetrics,
    compute_regression_metrics,
)
from routing.models.lstm_forecaster import LSTMHyperparameters, SegmentSpeedLSTMForecaster
from routing.models.xgboost_forecaster import (
    SegmentEtaXGBoostForecaster,
    XGBoostHyperparameters,
)


def detect_code_version() -> str:
    """Resolve current Git short commit SHA or fall back to package version."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        sha = res.stdout.strip()
        if res.returncode == 0 and sha:
            return f"git-{sha}"
    except Exception:
        pass
    return f"pkg-{__version__}"


@dataclass
class PipelineTrainingResult:
    run_timestamp_utc: str
    code_version: str
    dataset_version: str
    is_synthetic_data: bool
    preprocessing_version: str
    horizon_minutes: int
    bucket_minutes: int
    lookback_steps: int
    training_duration_seconds: float
    splits: PreparedTimeSplits
    lstm_model: SegmentSpeedLSTMForecaster
    xgb_model: SegmentEtaXGBoostForecaster
    lstm_metrics: dict[
        str, dict[str, Any]
    ]  # split -> {model, persistence_baseline, historical_baseline}
    xgb_metrics: dict[
        str, dict[str, Any]
    ]  # split -> {model, persistence_baseline, historical_baseline}
    warning: str | None

    def evaluation_summary_dict(self) -> dict[str, Any]:
        return {
            "run_timestamp_utc": self.run_timestamp_utc,
            "code_version": self.code_version,
            "dataset_version": self.dataset_version,
            "is_synthetic_data": self.is_synthetic_data,
            "preprocessing_version": self.preprocessing_version,
            "horizon_minutes": self.horizon_minutes,
            "bucket_minutes": self.bucket_minutes,
            "lookback_steps": self.lookback_steps,
            "training_duration_seconds": round(self.training_duration_seconds, 3),
            "partition_sizes": {
                "train": len(self.splits.train.y_speed),
                "val": len(self.splits.val.y_speed),
                "test": len(self.splits.test.y_speed),
            },
            "lstm_speed_kph_evaluation": self.lstm_metrics,
            "xgboost_eta_multiplier_evaluation": self.xgb_metrics,
            "xgboost_top_features": dict(list(self.xgb_model.feature_importances().items())[:10]),
            "warning": self.warning,
        }


def _attach_lstm_predictions_to_partition(
    part: SplitPartition,
    lstm_preds: np.ndarray,
) -> None:
    part.tabular_df["lstm_pred_speed_kph"] = lstm_preds.astype(np.float32)
    ff = part.tabular_df["free_flow_speed_kph"].to_numpy(dtype=np.float32)
    implied_mult = np.clip(ff / np.maximum(lstm_preds, 2.0), 0.5, 10.0).astype(np.float32)
    part.tabular_df["lstm_implied_eta_multiplier"] = implied_mult


def run_reproducible_training_pipeline(
    splits: PreparedTimeSplits,
    *,
    lstm_params: LSTMHyperparameters | None = None,
    xgb_params: XGBoostHyperparameters | None = None,
    device: str = "cpu",
) -> PipelineTrainingResult:
    """
    Train and evaluate LSTM (`speed_kph`) and XGBoost (`eta_multiplier`) against
    naive persistence and historical segment-hour baselines with zero temporal leakage.
    """
    t0 = time.perf_counter()

    # 1. Fit leakage-free historical baselines on Train ONLY
    hist_speed_base = HistoricalSegmentHourBaseline().fit(
        splits.train.tabular_df, splits.train.y_speed
    )
    hist_eta_base = HistoricalSegmentHourBaseline().fit(
        splits.train.tabular_df, splits.train.y_eta_mult
    )

    # 2. Train Stage-1 PyTorch LSTM on Train sequence windows (early stopping on Val)
    lstm = SegmentSpeedLSTMForecaster(params=lstm_params, device=device)
    lstm.fit(
        X_train_scaled=splits.train.X_seq_scaled,
        last_speed_train=splits.train.baseline_persist_speed,
        y_train=splits.train.y_speed,
        X_val_scaled=splits.val.X_seq_scaled,
        last_speed_val=splits.val.baseline_persist_speed,
        y_val=splits.val.y_speed,
    )

    # Generate causal LSTM speed forecasts per split (Test was never seen during LSTM fit!)
    lstm_Metrics: dict[str, dict[str, Any]] = {}
    for part in (splits.train, splits.val, splits.test):
        pred_speed = lstm.predict(part.X_seq_scaled, part.baseline_persist_speed)
        _attach_lstm_predictions_to_partition(part, pred_speed)
        m_lstm: RegressionMetrics = compute_regression_metrics(part.y_speed, pred_speed)
        m_pers: RegressionMetrics = compute_regression_metrics(
            part.y_speed, part.baseline_persist_speed
        )
        m_hist: RegressionMetrics = compute_regression_metrics(
            part.y_speed, hist_speed_base.predict(part.tabular_df)
        )
        lstm_Metrics[part.name] = {
            "lstm": m_lstm.to_dict(),
            "persistence_baseline": m_pers.to_dict(),
            "historical_hour_baseline": m_hist.to_dict(),
        }

    # 3. Train Stage-2 XGBoost on Train tabular + causal LSTM + aggregated Phase 3 CV summaries
    xgb_forecaster = SegmentEtaXGBoostForecaster(params=xgb_params)
    xgb_forecaster.fit(
        train_df=splits.train.tabular_df,
        y_train=splits.train.y_eta_mult,
        val_df=splits.val.tabular_df,
        y_val=splits.val.y_eta_mult,
    )

    xgb_metrics: dict[str, dict[str, Any]] = {}
    for part in (splits.train, splits.val, splits.test):
        pred_eta = xgb_forecaster.predict(part.tabular_df)
        m_xgb = compute_regression_metrics(part.y_eta_mult, pred_eta)
        m_pers_eta = compute_regression_metrics(part.y_eta_mult, part.baseline_persist_eta_mult)
        m_hist_eta = compute_regression_metrics(
            part.y_eta_mult, hist_eta_base.predict(part.tabular_df)
        )
        xgb_metrics[part.name] = {
            "xgboost": m_xgb.to_dict(),
            "persistence_baseline": m_pers_eta.to_dict(),
            "historical_hour_baseline": m_hist_eta.to_dict(),
        }

    elapsed = time.perf_counter() - t0
    return PipelineTrainingResult(
        run_timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        code_version=detect_code_version(),
        dataset_version=splits.dataset_version,
        is_synthetic_data=splits.is_synthetic,
        preprocessing_version=splits.preprocessing_version,
        horizon_minutes=splits.horizon_minutes,
        bucket_minutes=splits.bucket_minutes,
        lookback_steps=splits.lookback_steps,
        training_duration_seconds=elapsed,
        splits=splits,
        lstm_model=lstm,
        xgb_model=xgb_forecaster,
        lstm_metrics=lstm_Metrics,
        xgb_metrics=xgb_metrics,
        warning=SYNTHETIC_DATA_WARNING if splits.is_synthetic else None,
    )
