"""Causal feature engineering, 12-step sequence builder, and embargoed chronological splitter."""

from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

from routing.data.schema import (
    LSTM_SEQUENCE_FEATURES,
    ROAD_CLASS_TO_CODE,
    XGBOOST_TABULAR_FEATURES,
    ValidatedDataset,
)

PREPROCESSING_VERSION = "phase4-causal-v1.0"


class TemporalLeakageError(RuntimeError):
    """Raised when chronological train/validation/test boundaries overlap or violate embargo."""


@dataclass
class SplitPartition:
    name: str
    X_seq_raw: np.ndarray  # [N, lookback_steps, F_seq]
    X_seq_scaled: np.ndarray  # [N, lookback_steps, F_seq]
    tabular_df: pd.DataFrame  # [N, ...] aligned rows (includes issue_ts, target_ts, segment_id)
    y_speed: np.ndarray  # [N] target_speed_kph at t + horizon
    y_eta_mult: np.ndarray  # [N] target_eta_multiplier at t + horizon
    baseline_persist_speed: np.ndarray  # [N] speed_kph at t
    baseline_persist_eta_mult: np.ndarray  # [N] free_flow / max(speed_kph[t], 2.0)


@dataclass
class PreparedTimeSplits:
    dataset_version: str
    is_synthetic: bool
    preprocessing_version: str
    bucket_minutes: int
    horizon_minutes: int
    lookback_steps: int
    train: SplitPartition
    val: SplitPartition
    test: SplitPartition
    seq_scaler_mean: np.ndarray  # [F_seq] fitted on train ONLY
    seq_scaler_std: np.ndarray  # [F_seq] fitted on train ONLY
    reference_quantiles: dict[str, list[float]]  # deciles [0%, 10%, ..., 100%] fitted on train ONLY
    reference_stats: dict[str, dict[str, float]]  # {"mean": ..., "std": ...} fitted on train ONLY

    def scaler_artifact_dict(self) -> dict[str, Any]:
        return {
            "preprocessing_version": self.preprocessing_version,
            "bucket_minutes": self.bucket_minutes,
            "horizon_minutes": self.horizon_minutes,
            "lookback_steps": self.lookback_steps,
            "lstm_sequence_features": list(LSTM_SEQUENCE_FEATURES),
            "xgboost_tabular_features": list(XGBOOST_TABULAR_FEATURES),
            "seq_scaler_mean": [float(x) for x in self.seq_scaler_mean],
            "seq_scaler_std": [float(x) for x in self.seq_scaler_std],
            "reference_quantiles": self.reference_quantiles,
            "reference_stats": self.reference_stats,
        }


def _add_calendar_and_road_encodings(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(out["timestamp_utc"], utc=True)
    fractional_hour = ts.dt.hour.to_numpy(dtype=np.float32) + (
        ts.dt.minute.to_numpy(dtype=np.float32) / 60.0
    )
    dow = ts.dt.dayofweek.to_numpy(dtype=np.float32)

    out["hour_sin"] = np.sin(2.0 * np.pi * fractional_hour / 24.0).astype(np.float32)
    out["hour_cos"] = np.cos(2.0 * np.pi * fractional_hour / 24.0).astype(np.float32)
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0).astype(np.float32)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0).astype(np.float32)
    out["is_weekend"] = (dow >= 5.0).astype(np.float32)
    out["road_class_code"] = out["road_class"].map(ROAD_CLASS_TO_CODE).fillna(1).astype(np.float32)
    return out


def build_supervised_windows(
    validated: ValidatedDataset,
    *,
    bucket_minutes: int = 5,
    horizon_minutes: int = 15,
    lookback_steps: int = 12,
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Construct strictly causal 12-step sequential windows and tabular rows per segment.
    Drops any window or target that spans missing 5-minute buckets.
    """
    horizon_steps = horizon_minutes // bucket_minutes
    expected_delta = pd.Timedelta(minutes=bucket_minutes)

    enriched = _add_calendar_and_road_encodings(validated.dataframe)
    seq_windows: list[np.ndarray] = []
    tab_rows: list[dict[str, Any]] = []
    y_speeds: list[float] = []
    y_etas: list[float] = []

    for seg_id, group in enriched.groupby("segment_id", sort=True):
        grp = group.sort_values("timestamp_utc").reset_index(drop=True)
        n = len(grp)
        if n < lookback_steps + horizon_steps:
            continue

        ts_series = grp["timestamp_utc"]
        seq_matrix = grp[list(LSTM_SEQUENCE_FEATURES)].to_numpy(dtype=np.float32)
        speeds = grp["speed_kph"].to_numpy(dtype=np.float32)
        vols = grp["volume_veh_per_5m"].to_numpy(dtype=np.float32)
        occs = grp["occupancy_pct"].to_numpy(dtype=np.float32)
        ffs = grp["free_flow_speed_kph"].to_numpy(dtype=np.float32)
        lengths = grp["length_meters"].to_numpy(dtype=np.float32)
        lanes_arr = grp["lanes"].to_numpy(dtype=np.float32)
        rc_codes = grp["road_class_code"].to_numpy(dtype=np.float32)
        h_sin = grp["hour_sin"].to_numpy(dtype=np.float32)
        h_cos = grp["hour_cos"].to_numpy(dtype=np.float32)
        d_sin = grp["dow_sin"].to_numpy(dtype=np.float32)
        d_cos = grp["dow_cos"].to_numpy(dtype=np.float32)
        wknd = grp["is_weekend"].to_numpy(dtype=np.float32)
        cv_avail = grp["cv_available"].to_numpy(dtype=np.float32)
        cv_veh = grp["cv_vehicle_count"].to_numpy(dtype=np.float32)
        cv_obs = grp["cv_obstacle_area_ratio"].to_numpy(dtype=np.float32)
        cv_wat = grp["cv_water_area_ratio"].to_numpy(dtype=np.float32)
        cv_vis = grp["cv_visibility_score"].to_numpy(dtype=np.float32)

        expected_span = expected_delta * (lookback_steps - 1 + horizon_steps)
        for t_idx in range(lookback_steps - 1, n - horizon_steps):
            start_idx = t_idx - lookback_steps + 1
            target_idx = t_idx + horizon_steps
            # Guarantee exact contiguous 5-minute spacing across [start_idx .. target_idx]
            if (ts_series.iloc[target_idx] - ts_series.iloc[start_idx]) != expected_span:
                continue

            hist_speeds = speeds[start_idx : t_idx + 1]
            hist_vols = vols[start_idx : t_idx + 1]

            seq_windows.append(seq_matrix[start_idx : t_idx + 1])

            future_speed = float(speeds[target_idx])
            ff_now = float(ffs[t_idx])
            future_eta_mult = float(np.clip(ff_now / max(future_speed, 2.0), 0.5, 10.0))

            y_speeds.append(future_speed)
            y_etas.append(future_eta_mult)

            tab_rows.append(
                {
                    "segment_id": str(seg_id),
                    "issue_timestamp_utc": ts_series.iloc[t_idx],
                    "target_timestamp_utc": ts_series.iloc[target_idx],
                    "speed_kph": float(speeds[t_idx]),
                    "speed_lag_1": float(speeds[t_idx - 1]),
                    "speed_lag_3": float(speeds[max(start_idx, t_idx - 3)]),
                    "speed_roll_mean_12": float(np.mean(hist_speeds)),
                    "speed_roll_std_12": float(np.std(hist_speeds)),
                    "volume_veh_per_5m": float(vols[t_idx]),
                    "volume_roll_mean_12": float(np.mean(hist_vols)),
                    "occupancy_pct": float(occs[t_idx]),
                    "free_flow_speed_kph": ff_now,
                    "length_meters": float(lengths[t_idx]),
                    "lanes": float(lanes_arr[t_idx]),
                    "road_class_code": float(rc_codes[t_idx]),
                    "hour_sin": float(h_sin[t_idx]),
                    "hour_cos": float(h_cos[t_idx]),
                    "dow_sin": float(d_sin[t_idx]),
                    "dow_cos": float(d_cos[t_idx]),
                    "is_weekend": float(wknd[t_idx]),
                    # Placeholders populated causally by LSTM before XGBoost fit/predict
                    "lstm_pred_speed_kph": float(speeds[t_idx]),
                    "lstm_implied_eta_multiplier": float(
                        np.clip(ff_now / max(float(speeds[t_idx]), 2.0), 0.5, 10.0)
                    ),
                    "cv_available": float(cv_avail[t_idx]),
                    "cv_vehicle_count": float(cv_veh[t_idx]),
                    "cv_obstacle_area_ratio": float(cv_obs[t_idx]),
                    "cv_water_area_ratio": float(cv_wat[t_idx]),
                    "cv_visibility_score": float(cv_vis[t_idx]),
                }
            )

    if not seq_windows:
        raise ValueError(
            "Insufficient contiguous segment history to form lookback + horizon supervised windows."
        )

    tab_df = pd.DataFrame.from_records(tab_rows)
    # Sort globally by issue_timestamp_utc then segment_id
    order = np.lexsort((tab_df["segment_id"].to_numpy(), tab_df["issue_timestamp_utc"].to_numpy()))
    X_seq = np.stack(seq_windows, axis=0)[order]
    tab_df = tab_df.iloc[order].reset_index(drop=True)
    y_speed_arr = np.asarray(y_speeds, dtype=np.float32)[order]
    y_eta_arr = np.asarray(y_etas, dtype=np.float32)[order]
    return X_seq, tab_df, y_speed_arr, y_eta_arr


def verify_zero_temporal_leakage(
    train: SplitPartition, val: SplitPartition, test: SplitPartition
) -> None:
    """Assert strict chronological ordering AND zero target-to-input overlap across splits."""
    train_max_target = train.tabular_df["target_timestamp_utc"].max()
    val_min_issue = val.tabular_df["issue_timestamp_utc"].min()
    if train_max_target >= val_min_issue:
        raise TemporalLeakageError(
            f"Temporal leakage detected between train and val: "
            f"train max target_ts ({train_max_target}) >= val min issue_ts ({val_min_issue})."
        )

    val_max_target = val.tabular_df["target_timestamp_utc"].max()
    test_min_issue = test.tabular_df["issue_timestamp_utc"].min()
    if val_max_target >= test_min_issue:
        raise TemporalLeakageError(
            f"Temporal leakage detected between val and test: "
            f"val max target_ts ({val_max_target}) >= test min issue_ts ({test_min_issue})."
        )


def prepare_chronological_splits(
    validated: ValidatedDataset,
    *,
    bucket_minutes: int = 5,
    horizon_minutes: int = 15,
    lookback_steps: int = 12,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> PreparedTimeSplits:
    """
    Split supervised windows chronologically with an explicit embargo gap (`> horizon_minutes`)
    and fit normalization + drift reference quantiles strictly on the Train split.
    """
    X_seq, tab_df, y_speed, y_eta = build_supervised_windows(
        validated,
        bucket_minutes=bucket_minutes,
        horizon_minutes=horizon_minutes,
        lookback_steps=lookback_steps,
    )

    unique_ts = np.sort(tab_df["issue_timestamp_utc"].unique())
    if len(unique_ts) < 20:
        raise ValueError(
            f"Dataset has only {len(unique_ts)} unique issue timestamps; at least 20 required."
        )

    train_end_idx = int(len(unique_ts) * train_ratio) - 1
    val_end_idx = int(len(unique_ts) * (train_ratio + val_ratio)) - 1

    train_cutoff_ts = pd.Timestamp(unique_ts[train_end_idx])
    embargo = timedelta(minutes=horizon_minutes)
    val_start_ts = train_cutoff_ts + embargo
    val_cutoff_ts = pd.Timestamp(unique_ts[val_end_idx])
    test_start_ts = val_cutoff_ts + embargo

    issue_ts = tab_df["issue_timestamp_utc"]
    train_mask = (issue_ts <= train_cutoff_ts).to_numpy()
    val_mask = ((issue_ts > val_start_ts) & (issue_ts <= val_cutoff_ts)).to_numpy()
    test_mask = (issue_ts > test_start_ts).to_numpy()

    if not (train_mask.any() and val_mask.any() and test_mask.any()):
        raise ValueError(
            "Chronological split produced an empty partition after applying embargo; "
            "provide longer time coverage."
        )

    # Fit sequence StandardScaler STRICTLY on train split
    train_flat = X_seq[train_mask].reshape(-1, X_seq.shape[-1])
    seq_mean = train_flat.mean(axis=0).astype(np.float32)
    seq_std = np.where(train_flat.std(axis=0) < 1e-6, 1.0, train_flat.std(axis=0)).astype(
        np.float32
    )

    def _make_partition(name: str, mask: np.ndarray) -> SplitPartition:
        part_seq = X_seq[mask]
        part_scaled = ((part_seq - seq_mean) / seq_std).astype(np.float32)
        part_df = tab_df.loc[mask].reset_index(drop=True)
        persist_speed = part_df["speed_kph"].to_numpy(dtype=np.float32)
        ff = part_df["free_flow_speed_kph"].to_numpy(dtype=np.float32)
        persist_eta = np.clip(ff / np.maximum(persist_speed, 2.0), 0.5, 10.0).astype(np.float32)
        return SplitPartition(
            name=name,
            X_seq_raw=part_seq,
            X_seq_scaled=part_scaled,
            tabular_df=part_df,
            y_speed=y_speed[mask],
            y_eta_mult=y_eta[mask],
            baseline_persist_speed=persist_speed,
            baseline_persist_eta_mult=persist_eta,
        )

    train_part = _make_partition("train", train_mask)
    val_part = _make_partition("val", val_mask)
    test_part = _make_partition("test", test_mask)

    verify_zero_temporal_leakage(train_part, val_part, test_part)

    # Extract reference quantiles & stats strictly from train split for PSI data-drift monitoring
    monitored_cols = (
        "speed_kph",
        "volume_veh_per_5m",
        "occupancy_pct",
        "cv_vehicle_count",
        "cv_obstacle_area_ratio",
        "cv_water_area_ratio",
    )
    quantile_grid = np.linspace(0.0, 1.0, 11)
    ref_quantiles: dict[str, list[float]] = {}
    ref_stats: dict[str, dict[str, float]] = {}
    for col in monitored_cols:
        vals = train_part.tabular_df[col].to_numpy(dtype=np.float64)
        edges = np.quantile(vals, quantile_grid)
        ref_quantiles[col] = [round(float(e), 6) for e in edges]
        std_val = float(np.std(vals))
        ref_stats[col] = {
            "mean": round(float(np.mean(vals)), 6),
            "std": round(std_val if std_val > 1e-6 else 1.0, 6),
        }

    return PreparedTimeSplits(
        dataset_version=validated.dataset_version,
        is_synthetic=validated.is_synthetic,
        preprocessing_version=PREPROCESSING_VERSION,
        bucket_minutes=bucket_minutes,
        horizon_minutes=horizon_minutes,
        lookback_steps=lookback_steps,
        train=train_part,
        val=val_part,
        test=test_part,
        seq_scaler_mean=seq_mean,
        seq_scaler_std=seq_std,
        reference_quantiles=ref_quantiles,
        reference_stats=ref_stats,
    )


def build_online_segment_features(
    history_df: pd.DataFrame,
    *,
    seq_scaler_mean: np.ndarray,
    seq_scaler_std: np.ndarray,
    lookback_steps: int = 12,
) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Transform a segment's most recent `lookback_steps` observations into scaled LSTM sequence
    tensor `[1, lookback_steps, F_seq]` and initial single-row XGBoost feature DataFrame.
    """
    if len(history_df) < lookback_steps:
        raise ValueError(
            f"Online prediction requires at least {lookback_steps} contiguous steps; "
            f"got {len(history_df)}."
        )
    enriched = (
        _add_calendar_and_road_encodings(history_df.sort_values("timestamp_utc"))
        .tail(lookback_steps)
        .reset_index(drop=True)
    )

    seq_raw = enriched[list(LSTM_SEQUENCE_FEATURES)].to_numpy(dtype=np.float32)[None, :, :]
    seq_scaled = ((seq_raw - seq_scaler_mean) / seq_scaler_std).astype(np.float32)

    speeds = enriched["speed_kph"].to_numpy(dtype=np.float32)
    vols = enriched["volume_veh_per_5m"].to_numpy(dtype=np.float32)
    last = enriched.iloc[-1]
    ff_now = float(last["free_flow_speed_kph"])
    cur_speed = float(speeds[-1])

    row = pd.DataFrame.from_records(
        [
            {
                "segment_id": str(last["segment_id"]),
                "issue_timestamp_utc": last["timestamp_utc"],
                "speed_kph": cur_speed,
                "speed_lag_1": float(speeds[-2]),
                "speed_lag_3": float(speeds[max(0, len(speeds) - 4)]),
                "speed_roll_mean_12": float(np.mean(speeds)),
                "speed_roll_std_12": float(np.std(speeds)),
                "volume_veh_per_5m": float(vols[-1]),
                "volume_roll_mean_12": float(np.mean(vols)),
                "occupancy_pct": float(last["occupancy_pct"]),
                "free_flow_speed_kph": ff_now,
                "length_meters": float(last["length_meters"]),
                "lanes": float(last["lanes"]),
                "road_class_code": float(last["road_class_code"]),
                "hour_sin": float(last["hour_sin"]),
                "hour_cos": float(last["hour_cos"]),
                "dow_sin": float(last["dow_sin"]),
                "dow_cos": float(last["dow_cos"]),
                "is_weekend": float(last["is_weekend"]),
                "lstm_pred_speed_kph": cur_speed,
                "lstm_implied_eta_multiplier": float(
                    np.clip(ff_now / max(cur_speed, 2.0), 0.5, 10.0)
                ),
                "cv_available": float(last.get("cv_available", 1.0)),
                "cv_vehicle_count": float(last.get("cv_vehicle_count", 0.0)),
                "cv_obstacle_area_ratio": float(last.get("cv_obstacle_area_ratio", 0.0)),
                "cv_water_area_ratio": float(last.get("cv_water_area_ratio", 0.0)),
                "cv_visibility_score": float(last.get("cv_visibility_score", 1.0)),
            }
        ]
    )
    return seq_scaled, row
