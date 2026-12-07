"""Telemetry, Population Stability Index (PSI) drift detector, and ground-truth reconciler."""

import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from routing.models.baselines import compute_regression_metrics


@dataclass
class IssuedPredictionRecord:
    prediction_id: str
    segment_id: str
    target_timestamp_utc: str
    bundle_version: str
    predicted_speed_kph: float
    predicted_eta_multiplier: float
    issued_at_epoch: float


def calculate_feature_psi(reference_edges: list[float], observed_values: np.ndarray) -> float:
    """
    Calculate Population Stability Index (PSI) across training decile bins.
      - PSI < 0.10: healthy / no significant distribution shift
      - 0.10 <= PSI < 0.25: moderate drift warning
      - PSI >= 0.25: critical feature drift
    """
    obs = np.asarray(observed_values, dtype=np.float64)
    obs = obs[np.isfinite(obs)]
    if obs.size < 5 or len(reference_edges) < 3:
        return 0.0

    # Deduplicate internal bin edges while spanning (-inf, +inf) at extremes
    interior = sorted({float(e) for e in reference_edges[1:-1]})
    if not interior:
        return 0.0

    bins = np.asarray([-np.inf, *interior, np.inf], dtype=np.float64)
    n_bins = len(bins) - 1
    expected_prop = np.full(n_bins, 1.0 / n_bins, dtype=np.float64)

    counts, _ = np.histogram(obs, bins=bins)
    actual_prop = np.clip(counts / float(obs.size), 1e-4, 1.0)
    expected_prop = np.clip(expected_prop, 1e-4, 1.0)

    psi = float(np.sum((actual_prop - expected_prop) * np.log(actual_prop / expected_prop)))
    return round(max(0.0, psi), 5)


class PredictionMonitor:
    """Tracks latency percentiles, errors, feature drift, and realized ground-truth quality."""

    def __init__(
        self,
        *,
        window_size: int = 1000,
        psi_warning_threshold: float = 0.10,
        psi_critical_threshold: float = 0.25,
    ) -> None:
        self._window_size = window_size
        self._psi_warn = psi_warning_threshold
        self._psi_crit = psi_critical_threshold

        self.requests_total: int = 0
        self.failures_total: int = 0
        self.fallbacks_signaled_total: int = 0
        self._latencies_ms: deque[float] = deque(maxlen=window_size)
        self._request_timestamps: deque[float] = deque(maxlen=window_size)

        # Rolling feature observations for live PSI & z-score drift computation
        self._feature_buffers: dict[str, deque[float]] = {}

        # Issued predictions indexed by prediction_id AND (segment_id, target_timestamp_utc)
        self._issued_by_id: dict[str, IssuedPredictionRecord] = {}
        self._issued_by_seg_ts: dict[tuple[str, str], str] = {}
        self._issued_order: deque[str] = deque(maxlen=window_size * 4)

        # Matched realized ground-truth pairs
        self._matched_speed_pairs: deque[tuple[float, float]] = deque(maxlen=window_size)
        self._matched_eta_pairs: deque[tuple[float, float]] = deque(maxlen=window_size)

    def record_prediction_call(
        self,
        *,
        latency_ms: float,
        failed: bool = False,
        feature_df: pd.DataFrame | None = None,
    ) -> None:
        now = time.time()
        self.requests_total += 1
        self._request_timestamps.append(now)
        self._latencies_ms.append(float(latency_ms))
        if failed:
            self.failures_total += 1

        if feature_df is not None and not feature_df.empty:
            for col in (
                "speed_kph",
                "volume_veh_per_5m",
                "occupancy_pct",
                "cv_vehicle_count",
                "cv_obstacle_area_ratio",
                "cv_water_area_ratio",
            ):
                if col in feature_df.columns:
                    buf = self._feature_buffers.setdefault(col, deque(maxlen=self._window_size))
                    for val in feature_df[col].to_numpy(dtype=np.float64):
                        if np.isfinite(val):
                            buf.append(float(val))

    def register_issued_prediction(self, record: IssuedPredictionRecord) -> None:
        if len(self._issued_order) == self._issued_order.maxlen:
            oldest_id = self._issued_order.popleft()
            old_rec = self._issued_by_id.pop(oldest_id, None)
            if old_rec is not None:
                self._issued_by_seg_ts.pop((old_rec.segment_id, old_rec.target_timestamp_utc), None)
        self._issued_order.append(record.prediction_id)
        self._issued_by_id[record.prediction_id] = record
        self._issued_by_seg_ts[(record.segment_id, record.target_timestamp_utc)] = (
            record.prediction_id
        )

    def reconcile_ground_truth(
        self,
        *,
        actual_speed_kph: float | None = None,
        actual_eta_multiplier: float | None = None,
        prediction_id: str | None = None,
        segment_id: str | None = None,
        target_timestamp_utc: str | None = None,
    ) -> dict[str, Any]:
        """Match delayed ground truth against an issued forecast to update live MAE/RMSE/R²."""
        matched: IssuedPredictionRecord | None = None
        if prediction_id and prediction_id in self._issued_by_id:
            matched = self._issued_by_id[prediction_id]
        elif segment_id and target_timestamp_utc:
            norm_ts = pd.to_datetime(target_timestamp_utc, utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")
            pid = self._issued_by_seg_ts.get((segment_id, norm_ts))
            if pid:
                matched = self._issued_by_id.get(pid)

        if matched is None:
            return {"matched": False, "reason": "prediction_not_found_in_window"}

        if actual_speed_kph is not None:
            self._matched_speed_pairs.append((float(actual_speed_kph), matched.predicted_speed_kph))
        if actual_eta_multiplier is not None:
            self._matched_eta_pairs.append(
                (float(actual_eta_multiplier), matched.predicted_eta_multiplier)
            )

        return {
            "matched": True,
            "prediction_id": matched.prediction_id,
            "segment_id": matched.segment_id,
            "bundle_version": matched.bundle_version,
            "speed_error_kph": (
                round(abs(float(actual_speed_kph) - matched.predicted_speed_kph), 4)
                if actual_speed_kph is not None
                else None
            ),
            "eta_multiplier_error": (
                round(abs(float(actual_eta_multiplier) - matched.predicted_eta_multiplier), 4)
                if actual_eta_multiplier is not None
                else None
            ),
        }

    def compute_drift_report(
        self,
        reference_quantiles: dict[str, list[float]] | None,
        reference_stats: dict[str, dict[str, float]] | None,
    ) -> dict[str, Any]:
        if not reference_quantiles or not reference_stats:
            return {"status": "no_reference_distribution", "features": {}}

        feat_reports: dict[str, Any] = {}
        overall_status = "healthy"

        for col, edges in reference_quantiles.items():
            buf = self._feature_buffers.get(col)
            if not buf or len(buf) < 5:
                feat_reports[col] = {
                    "samples": len(buf) if buf else 0,
                    "psi": 0.0,
                    "mean_z_shift": 0.0,
                    "status": "insufficient_samples",
                }
                continue

            arr = np.asarray(buf, dtype=np.float64)
            psi = calculate_feature_psi(edges, arr)
            ref_mean = reference_stats.get(col, {}).get("mean", 0.0)
            ref_std = max(reference_stats.get(col, {}).get("std", 1.0), 1e-6)
            z_shift = round(abs(float(np.mean(arr)) - ref_mean) / ref_std, 4)

            if psi >= self._psi_crit or z_shift >= 3.0:
                f_status = "critical"
                overall_status = "critical"
            elif psi >= self._psi_warn or z_shift >= 2.0:
                f_status = "warning"
                if overall_status == "healthy":
                    overall_status = "warning"
            else:
                f_status = "healthy"

            feat_reports[col] = {
                "samples": int(arr.size),
                "psi": psi,
                "mean_z_shift": z_shift,
                "observed_mean": round(float(np.mean(arr)), 4),
                "reference_mean": round(float(ref_mean), 4),
                "status": f_status,
            }

        return {"status": overall_status, "features": feat_reports}

    def snapshot(
        self,
        *,
        reference_quantiles: dict[str, list[float]] | None = None,
        reference_stats: dict[str, dict[str, float]] | None = None,
        queue_stats: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        recent_1m = sum(1 for ts in self._request_timestamps if now - ts <= 60.0)
        lats = sorted(self._latencies_ms)

        def _pct(q: float) -> float:
            if not lats:
                return 0.0
            idx = min(len(lats) - 1, int(round((q / 100.0) * (len(lats) - 1))))
            return round(lats[idx], 3)

        speed_quality = None
        if len(self._matched_speed_pairs) >= 2:
            yt, yp = zip(*self._matched_speed_pairs, strict=True)
            speed_quality = compute_regression_metrics(np.asarray(yt), np.asarray(yp)).to_dict()

        eta_quality = None
        if len(self._matched_eta_pairs) >= 2:
            yt, yp = zip(*self._matched_eta_pairs, strict=True)
            eta_quality = compute_regression_metrics(np.asarray(yt), np.asarray(yp)).to_dict()

        return {
            "requests_total": self.requests_total,
            "failures_total": self.failures_total,
            "fallbacks_signaled_total": self.fallbacks_signaled_total,
            "rps_1m": round(recent_1m / 60.0, 4),
            "latency_ms": {
                "p50": _pct(50.0),
                "p95": _pct(95.0),
                "p99": _pct(99.0),
            },
            "drift": self.compute_drift_report(reference_quantiles, reference_stats),
            "realized_quality": {
                "matched_speed_count": len(self._matched_speed_pairs),
                "matched_eta_count": len(self._matched_eta_pairs),
                "speed_kph_metrics": speed_quality,
                "eta_multiplier_metrics": eta_quality,
            },
            "traffic_queue": queue_stats or {},
        }
