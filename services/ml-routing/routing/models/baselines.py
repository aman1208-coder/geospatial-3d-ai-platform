"""Evaluation metrics (MAE, RMSE, R2) and leakage-free persistence & historical baselines."""

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclass(frozen=True)
class RegressionMetrics:
    mae: float
    rmse: float
    r2: float
    n_samples: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> RegressionMetrics:
    """Compute finite MAE, RMSE, and R² scores."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError(f"Mismatched or empty evaluation arrays: {yt.shape} vs {yp.shape}")
    if not (np.isfinite(yt).all() and np.isfinite(yp).all()):
        raise ValueError("Non-finite values encountered while computing regression metrics.")

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp)) if yt.size > 1 else 0.0
    return RegressionMetrics(
        mae=round(mae, 5),
        rmse=round(rmse, 5),
        r2=round(r2, 5),
        n_samples=int(yt.size),
    )


class HistoricalSegmentHourBaseline:
    """
    Leakage-free historical baseline fitted strictly on Train `(segment_id, hour, is_weekend)`.
    """

    def __init__(self) -> None:
        self._bucket_means: dict[tuple[str, int, int], float] = {}
        self._segment_means: dict[str, float] = {}
        self._global_mean: float = 1.0

    @staticmethod
    def _extract_hour(df: pd.DataFrame) -> np.ndarray:
        ts = pd.to_datetime(df["issue_timestamp_utc"], utc=True)
        return ts.dt.hour.to_numpy(dtype=np.int32)

    def fit(self, train_df: pd.DataFrame, y_train: np.ndarray) -> "HistoricalSegmentHourBaseline":
        work = pd.DataFrame(
            {
                "segment_id": train_df["segment_id"].astype(str).to_numpy(),
                "hour": self._extract_hour(train_df),
                "wknd": train_df["is_weekend"].to_numpy(dtype=np.int32),
                "y": np.asarray(y_train, dtype=np.float64),
            }
        )
        self._global_mean = float(work["y"].mean())
        self._segment_means = {
            str(seg): float(val) for seg, val in work.groupby("segment_id")["y"].mean().items()
        }
        self._bucket_means = {
            (str(k[0]), int(k[1]), int(k[2])): float(val)
            for k, val in work.groupby(["segment_id", "hour", "wknd"])["y"].mean().items()
        }
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        segs = df["segment_id"].astype(str).to_numpy()
        hours = self._extract_hour(df)
        wknds = df["is_weekend"].to_numpy(dtype=np.int32)
        preds = np.empty(len(df), dtype=np.float32)
        for i in range(len(df)):
            key = (str(segs[i]), int(hours[i]), int(wknds[i]))
            if key in self._bucket_means:
                preds[i] = self._bucket_means[key]
            elif str(segs[i]) in self._segment_means:
                preds[i] = self._segment_means[str(segs[i])]
            else:
                preds[i] = self._global_mean
        return preds
