"""Tests for PII rejection, embargoed time splits, zero leakage, and LSTM/XGBoost pipelines."""

import pandas as pd
import pytest

from routing.config import MLRoutingSettings
from routing.data.preprocessing import (
    TemporalLeakageError,
    prepare_chronological_splits,
    verify_zero_temporal_leakage,
)
from routing.data.schema import TelemetryValidationError, validate_telemetry_dataframe
from routing.data.synthetic import generate_synthetic_telemetry
from routing.models.lstm_forecaster import LSTMHyperparameters
from routing.models.pipeline import run_reproducible_training_pipeline
from routing.models.xgboost_forecaster import XGBoostHyperparameters


def test_pii_rejection_and_production_synthetic_guard() -> None:
    ds = generate_synthetic_telemetry(days=2, seed=7)
    tainted = ds.dataframe.head(30).copy()
    tainted["device_id"] = "imei-999111"

    with pytest.raises(TelemetryValidationError, match="forbidden personal/device"):
        validate_telemetry_dataframe(tainted)

    with pytest.raises(ValueError, match="ALLOW_SYNTHETIC_SAMPLE_PIPELINE"):
        MLRoutingSettings(
            environment="production",
            allow_synthetic_sample_pipeline=True,
        )


def test_embargo_prevents_temporal_leakage_and_models_beat_persistence() -> None:
    ds = generate_synthetic_telemetry(days=4, seed=42)
    splits = prepare_chronological_splits(
        ds,
        bucket_minutes=5,
        horizon_minutes=15,
        lookback_steps=12,
    )

    # Strict embargo check: train targets (+15m) end strictly before val inputs start
    assert (
        splits.train.tabular_df["target_timestamp_utc"].max()
        < splits.val.tabular_df["issue_timestamp_utc"].min()
    )
    assert (
        splits.val.tabular_df["target_timestamp_utc"].max()
        < splits.test.tabular_df["issue_timestamp_utc"].min()
    )

    # Deliberately corrupting val timestamp triggers TemporalLeakageError
    leaked_val = splits.val
    orig_ts = leaked_val.tabular_df["issue_timestamp_utc"].iloc[0]
    leaked_val.tabular_df.loc[0, "issue_timestamp_utc"] = pd.Timestamp(
        splits.train.tabular_df["target_timestamp_utc"].max()
    )
    with pytest.raises(TemporalLeakageError):
        verify_zero_temporal_leakage(splits.train, leaked_val, splits.test)
    leaked_val.tabular_df.loc[0, "issue_timestamp_utc"] = orig_ts

    # Train reproducible two-stage LSTM + XGBoost pipeline and confirm both beat persistence
    result = run_reproducible_training_pipeline(
        splits,
        lstm_params=LSTMHyperparameters(max_epochs=15, patience=4, seed=42, cpu_threads=2),
        xgb_params=XGBoostHyperparameters(n_estimators=120, seed=42, cpu_threads=2),
    )

    lstm_test = result.lstm_metrics["test"]
    assert lstm_test["lstm"]["rmse"] < lstm_test["persistence_baseline"]["rmse"]
    assert lstm_test["lstm"]["r2"] > lstm_test["persistence_baseline"]["r2"]

    xgb_test = result.xgb_metrics["test"]
    assert xgb_test["xgboost"]["rmse"] < xgb_test["persistence_baseline"]["rmse"]
    assert xgb_test["xgboost"]["r2"] > xgb_test["persistence_baseline"]["r2"]
