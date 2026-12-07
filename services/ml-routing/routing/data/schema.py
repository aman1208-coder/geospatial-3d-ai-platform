"""Data dictionary contracts, PII guardrails, and CSV/Parquet telemetry validator."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SYNTHETIC_DATA_WARNING = (
    "SYNTHETIC_SAMPLE_PIPELINE_ONLY: Generated road-segment data used for pipeline "
    "verification. Do NOT claim real-world traffic accuracy without permitted sensor data."
)

# Forbidden personal / device-level tracking columns (strict privacy & lawful-basis guardrail)
FORBIDDEN_PII_COLUMNS: frozenset[str] = frozenset(
    {
        "user_id",
        "driver_id",
        "person_id",
        "device_id",
        "advertising_id",
        "imei",
        "imsi",
        "mac_address",
        "ip_address",
        "phone_number",
        "email",
        "license_plate",
        "vin",
        "home_address",
        "raw_gps_trace",
        "trip_user_hash",
    }
)

VALID_ROAD_CLASSES: tuple[str, ...] = ("motorway", "arterial", "collector", "local")
ROAD_CLASS_TO_CODE: dict[str, int] = {name: idx for idx, name in enumerate(VALID_ROAD_CLASSES)}

REQUIRED_RAW_COLUMNS: tuple[str, ...] = (
    "segment_id",
    "timestamp_utc",
    "speed_kph",
    "free_flow_speed_kph",
    "length_meters",
    "volume_veh_per_5m",
    "occupancy_pct",
    "road_class",
    "lanes",
)

OPTIONAL_VISION_COLUMNS: tuple[str, ...] = (
    "cv_vehicle_count",
    "cv_obstacle_area_ratio",
    "cv_water_area_ratio",
    "cv_visibility_score",
)

# Sequential features fed to PyTorch LSTM at each of the `lookback_steps` (12 x 7)
LSTM_SEQUENCE_FEATURES: tuple[str, ...] = (
    "speed_kph",
    "free_flow_speed_kph",
    "volume_veh_per_5m",
    "occupancy_pct",
    "hour_sin",
    "hour_cos",
    "is_weekend",
)

# Structured tabular features fed to XGBoost (causal lags + LSTM speed + aggregated CV)
XGBOOST_TABULAR_FEATURES: tuple[str, ...] = (
    "speed_kph",
    "speed_lag_1",
    "speed_lag_3",
    "speed_roll_mean_12",
    "speed_roll_std_12",
    "volume_veh_per_5m",
    "volume_roll_mean_12",
    "occupancy_pct",
    "free_flow_speed_kph",
    "length_meters",
    "lanes",
    "road_class_code",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "lstm_pred_speed_kph",
    "lstm_implied_eta_multiplier",
    "cv_available",
    "cv_vehicle_count",
    "cv_obstacle_area_ratio",
    "cv_water_area_ratio",
    "cv_visibility_score",
)


class TelemetryValidationError(ValueError):
    """Raised when input road-segment telemetry violates schema, bounds, or PII rules."""


@dataclass(frozen=True)
class ValidatedDataset:
    dataframe: pd.DataFrame
    dataset_version: str
    is_synthetic: bool
    num_rows: int
    num_segments: int
    min_timestamp_utc: str
    max_timestamp_utc: str


def compute_dataframe_version_hash(df: pd.DataFrame, *, is_synthetic: bool) -> str:
    """Compute a deterministic SHA-256 dataset version digest over sorted canonical columns."""
    canonical_cols = sorted(
        c for c in df.columns if c in (*REQUIRED_RAW_COLUMNS, *OPTIONAL_VISION_COLUMNS)
    )
    subset = df[canonical_cols].copy()
    if "timestamp_utc" in subset.columns:
        subset["timestamp_utc"] = pd.to_datetime(subset["timestamp_utc"], utc=True).dt.strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
    row_hashes = pd.util.hash_pandas_object(subset, index=False).to_numpy(dtype=np.uint64)
    digest = hashlib.sha256()
    digest.update(f"synthetic={is_synthetic};cols={','.join(canonical_cols)};".encode())
    digest.update(row_hashes.tobytes())
    prefix = "syn" if is_synthetic else "real"
    return f"{prefix}-{digest.hexdigest()[:16]}"


def validate_telemetry_dataframe(
    raw_df: pd.DataFrame,
    *,
    is_synthetic: bool = False,
    bucket_minutes: int = 5,
) -> ValidatedDataset:
    """Validate road-segment telemetry for PII absence, schema completeness, and bounds."""
    if raw_df.empty:
        raise TelemetryValidationError("Telemetry dataset is empty.")

    lower_col_map = {col.lower().strip(): col for col in raw_df.columns}
    pii_found = sorted(FORBIDDEN_PII_COLUMNS.intersection(lower_col_map.keys()))
    if pii_found:
        raise TelemetryValidationError(
            f"Dataset rejected: contains forbidden personal/device tracking columns {pii_found}. "
            "Supply aggregated road-segment observations only."
        )

    missing_cols = [col for col in REQUIRED_RAW_COLUMNS if col not in raw_df.columns]
    if missing_cols:
        raise TelemetryValidationError(f"Dataset missing required columns: {missing_cols}")

    df = raw_df.copy()
    df["segment_id"] = df["segment_id"].astype(str).str.strip()
    if (df["segment_id"] == "").any():
        raise TelemetryValidationError("Column 'segment_id' contains blank identifiers.")

    try:
        df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    except Exception as exc:
        raise TelemetryValidationError(f"Invalid UTC timestamps in 'timestamp_utc': {exc}") from exc

    if df["timestamp_utc"].isna().any():
        raise TelemetryValidationError("Column 'timestamp_utc' contains null timestamps.")

    if df.duplicated(subset=["segment_id", "timestamp_utc"]).any():
        raise TelemetryValidationError(
            "Dataset contains duplicate (segment_id, timestamp_utc) observations."
        )

    # Check value bounds
    numeric_bounds: dict[str, tuple[float, float]] = {
        "speed_kph": (0.5, 180.0),
        "free_flow_speed_kph": (10.0, 150.0),
        "length_meters": (5.0, 100_000.0),
        "volume_veh_per_5m": (0.0, 5000.0),
        "occupancy_pct": (0.0, 100.0),
        "lanes": (1.0, 12.0),
    }
    for col, (lo, hi) in numeric_bounds.items():
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.isna().any() or not np.isfinite(vals.to_numpy()).all():
            raise TelemetryValidationError(f"Column '{col}' contains NaN or non-finite values.")
        if (vals < lo).any() or (vals > hi).any():
            raise TelemetryValidationError(
                f"Column '{col}' has values outside permitted range [{lo}, {hi}]."
            )
        df[col] = vals.astype(np.float32 if col != "lanes" else np.int16)

    invalid_classes = set(df["road_class"].astype(str).unique()) - set(VALID_ROAD_CLASSES)
    if invalid_classes:
        raise TelemetryValidationError(
            f"Unsupported road_class values {sorted(invalid_classes)}; "
            f"expected {list(VALID_ROAD_CLASSES)}."
        )

    # Normalize optional Phase 3 vision summary columns cleanly
    has_any_cv = pd.Series(False, index=df.index)
    for cv_col in OPTIONAL_VISION_COLUMNS:
        if cv_col in df.columns:
            parsed = pd.to_numeric(df[cv_col], errors="coerce")
            has_any_cv = has_any_cv | parsed.notna()
            default_val = 1.0 if cv_col == "cv_visibility_score" else 0.0
            df[cv_col] = parsed.fillna(default_val).astype(np.float32)
        else:
            default_val = 1.0 if cv_col == "cv_visibility_score" else 0.0
            df[cv_col] = np.float32(default_val)

    for ratio_col in ("cv_obstacle_area_ratio", "cv_water_area_ratio", "cv_visibility_score"):
        if ((df[ratio_col] < 0.0) | (df[ratio_col] > 1.0)).any():
            raise TelemetryValidationError(
                f"Vision column '{ratio_col}' must lie within [0.0, 1.0]."
            )
    if (df["cv_vehicle_count"] < 0.0).any():
        raise TelemetryValidationError("Vision column 'cv_vehicle_count' cannot be negative.")

    df["cv_available"] = has_any_cv.astype(np.float32)

    # Sort deterministically by time then segment_id
    df = df.sort_values(["timestamp_utc", "segment_id"]).reset_index(drop=True)

    # Verify timestamp grid alignment
    minute_mods = (df["timestamp_utc"].dt.minute % bucket_minutes != 0) | (
        df["timestamp_utc"].dt.second != 0
    )
    if minute_mods.any():
        raise TelemetryValidationError(
            f"All 'timestamp_utc' entries must align to {bucket_minutes}-minute UTC boundaries."
        )

    version_hash = compute_dataframe_version_hash(df, is_synthetic=is_synthetic)
    return ValidatedDataset(
        dataframe=df,
        dataset_version=version_hash,
        is_synthetic=is_synthetic,
        num_rows=len(df),
        num_segments=int(df["segment_id"].nunique()),
        min_timestamp_utc=df["timestamp_utc"].min().strftime("%Y-%m-%dT%H:%M:%SZ"),
        max_timestamp_utc=df["timestamp_utc"].max().strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


def load_telemetry_file(
    file_path: str | Path,
    *,
    is_synthetic: bool = False,
    bucket_minutes: int = 5,
) -> ValidatedDataset:
    """Load CSV or Parquet road-segment telemetry from disk and run full validation."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Telemetry dataset file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        raw_df = pd.read_csv(path)
    elif suffix in (".parquet", ".pq"):
        raw_df = pd.read_parquet(path)
    else:
        raise TelemetryValidationError(
            f"Unsupported dataset format '{suffix}'. Use .csv or .parquet."
        )
    return validate_telemetry_dataframe(
        raw_df, is_synthetic=is_synthetic, bucket_minutes=bucket_minutes
    )


def describe_data_dictionary() -> dict[str, Any]:
    """Return structured metadata describing the Phase 4 data contract."""
    return {
        "required_raw_columns": list(REQUIRED_RAW_COLUMNS),
        "optional_vision_columns": list(OPTIONAL_VISION_COLUMNS),
        "forbidden_pii_columns": sorted(FORBIDDEN_PII_COLUMNS),
        "lstm_sequence_features": list(LSTM_SEQUENCE_FEATURES),
        "xgboost_tabular_features": list(XGBOOST_TABULAR_FEATURES),
        "valid_road_classes": list(VALID_ROAD_CLASSES),
    }
