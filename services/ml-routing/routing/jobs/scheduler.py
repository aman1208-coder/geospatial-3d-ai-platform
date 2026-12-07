"""Redis/memory batch prediction store and periodic training / batch-inference scheduler."""

import asyncio
import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import redis.asyncio as aioredis
from redis.exceptions import RedisError

from routing.config import MLRoutingSettings
from routing.data.preprocessing import (
    build_online_segment_features,
    prepare_chronological_splits,
)
from routing.data.schema import ValidatedDataset, load_telemetry_file
from routing.data.synthetic import generate_synthetic_telemetry
from routing.jobs.queue import ScheduledJobStatus, TrafficJobQueue
from routing.models.lstm_forecaster import LSTMHyperparameters
from routing.models.pipeline import run_reproducible_training_pipeline
from routing.models.xgboost_forecaster import (
    XGBoostHyperparameters,
    compute_segment_hazard_risk,
)
from routing.monitoring.tracker import IssuedPredictionRecord, PredictionMonitor
from routing.registry.manager import LoadedChampionBundle, ModelRegistryManager

logger = logging.getLogger(__name__)


@dataclass
class SegmentForecastRecord:
    prediction_id: str
    segment_id: str
    predicted_speed_kph: float
    predicted_eta_multiplier: float
    predicted_hazard_risk: float
    free_flow_speed_kph: float
    length_meters: float
    observed_at_utc: str
    predicted_for_utc: str
    expires_at_utc: str
    bundle_version: str
    is_synthetic_data: bool

    def age_seconds(self, now: datetime | None = None) -> float:
        ref = now or datetime.now(UTC)
        obs = datetime.fromisoformat(self.observed_at_utc.replace("Z", "+00:00"))
        return max(0.0, (ref - obs).total_seconds())

    def is_stale(self, staleness_ttl_seconds: int, now: datetime | None = None) -> bool:
        ref = now or datetime.now(UTC)
        exp = datetime.fromisoformat(self.expires_at_utc.replace("Z", "+00:00"))
        if ref > exp:
            return True
        return self.age_seconds(ref) > float(staleness_ttl_seconds)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PredictionBatchStore:
    """Stores latest batch segment forecasts in Redis with resilient in-memory mirror."""

    KEY_PREFIX = "mlrouting:seg_forecast:"

    def __init__(
        self,
        *,
        redis_url: str = "redis://localhost:6379/0",
        redis_client: aioredis.Redis | None = None,
        staleness_ttl_seconds: int = 900,
    ) -> None:
        self._redis = redis_client or aioredis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=1.5,
            socket_timeout=1.5,
        )
        self._owns_redis = redis_client is None
        self.staleness_ttl_seconds = staleness_ttl_seconds
        self._memory: dict[str, SegmentForecastRecord] = {}

    async def close(self) -> None:
        if self._owns_redis:
            await self._redis.aclose()

    def put_many_sync_mirror(self, records: list[SegmentForecastRecord]) -> None:
        for rec in records:
            self._memory[rec.segment_id] = rec

    async def publish_batch(self, records: list[SegmentForecastRecord]) -> None:
        self.put_many_sync_mirror(records)
        # Retain keys for 4x staleness_ttl so expired entries explicitly surface as stale
        redis_ttl = max(300, self.staleness_ttl_seconds * 4)
        try:
            pipe = self._redis.pipeline()
            for rec in records:
                pipe.setex(
                    f"{self.KEY_PREFIX}{rec.segment_id}",
                    redis_ttl,
                    json.dumps(rec.to_dict()),
                )
            await pipe.execute()
        except (RedisError, OSError) as exc:
            logger.debug("Redis batch forecast publish skipped (%s); using memory mirror.", exc)

    async def get_forecasts(
        self,
        segment_ids: list[str] | None = None,
    ) -> dict[str, SegmentForecastRecord]:
        target_ids = segment_ids or list(self._memory.keys())
        if not target_ids:
            return {}

        results: dict[str, SegmentForecastRecord] = {}
        try:
            keys = [f"{self.KEY_PREFIX}{sid}" for sid in target_ids]
            raw_list = await self._redis.mget(keys)
            for sid, raw in zip(target_ids, raw_list, strict=True):
                if isinstance(raw, str):
                    results[sid] = SegmentForecastRecord(**json.loads(raw))
                elif sid in self._memory:
                    results[sid] = self._memory[sid]
            return results
        except (RedisError, OSError):
            return {sid: self._memory[sid] for sid in target_ids if sid in self._memory}

    def clear_all_sync(self) -> None:
        self._memory.clear()


def predict_for_segment_histories(
    champion: LoadedChampionBundle,
    telemetry_df: pd.DataFrame,
    *,
    staleness_ttl_seconds: int = 900,
    reference_now_utc: datetime | None = None,
    monitor: PredictionMonitor | None = None,
) -> list[SegmentForecastRecord]:
    """Run two-stage LSTM -> XGBoost inference across each segment's latest 12-step window."""
    t0 = time.perf_counter()
    now_utc = reference_now_utc or datetime.now(UTC)
    records: list[SegmentForecastRecord] = []
    feature_rows: list[pd.DataFrame] = []

    for _seg_id, group in telemetry_df.groupby("segment_id", sort=True):
        if len(group) < champion.lookback_steps:
            continue
        seq_scaled, row_df = build_online_segment_features(
            group,
            seq_scaler_mean=champion.seq_scaler_mean,
            seq_scaler_std=champion.seq_scaler_std,
            lookback_steps=champion.lookback_steps,
        )
        last_speed = np.asarray([float(row_df["speed_kph"].iloc[0])], dtype=np.float32)
        pred_speed_arr = champion.lstm_model.predict(seq_scaled, last_speed)
        pred_speed = float(pred_speed_arr[0])
        ff = float(row_df["free_flow_speed_kph"].iloc[0])

        row_df["lstm_pred_speed_kph"] = np.float32(pred_speed)
        row_df["lstm_implied_eta_multiplier"] = np.float32(
            np.clip(ff / max(pred_speed, 2.0), 0.5, 10.0)
        )
        pred_eta_arr = champion.xgb_model.predict(row_df)
        pred_eta = float(pred_eta_arr[0])
        hazard_arr = compute_segment_hazard_risk(row_df, pred_eta_arr)
        pred_hazard = float(hazard_arr[0])
        feature_rows.append(row_df)

        obs_dt = now_utc
        target_dt = obs_dt + timedelta(minutes=champion.horizon_minutes)
        exp_dt = obs_dt + timedelta(seconds=staleness_ttl_seconds)

        pid = f"pred-{uuid.uuid4().hex[:12]}"
        rec = SegmentForecastRecord(
            prediction_id=pid,
            segment_id=str(row_df["segment_id"].iloc[0]),
            predicted_speed_kph=round(pred_speed, 3),
            predicted_eta_multiplier=round(pred_eta, 4),
            predicted_hazard_risk=round(pred_hazard, 4),
            free_flow_speed_kph=round(ff, 2),
            length_meters=round(float(row_df["length_meters"].iloc[0]), 2),
            observed_at_utc=obs_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            predicted_for_utc=target_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            expires_at_utc=exp_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            bundle_version=champion.bundle_version,
            is_synthetic_data=champion.is_synthetic_data,
        )
        records.append(rec)
        if monitor is not None:
            monitor.register_issued_prediction(
                IssuedPredictionRecord(
                    prediction_id=pid,
                    segment_id=rec.segment_id,
                    target_timestamp_utc=rec.predicted_for_utc,
                    bundle_version=champion.bundle_version,
                    predicted_speed_kph=rec.predicted_speed_kph,
                    predicted_eta_multiplier=rec.predicted_eta_multiplier,
                    issued_at_epoch=time.time(),
                )
            )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if monitor is not None:
        combined_df = pd.concat(feature_rows, ignore_index=True) if feature_rows else None
        monitor.record_prediction_call(
            latency_ms=elapsed_ms,
            failed=False,
            feature_df=combined_df,
        )
    return records


class PredictiveRoutingScheduler:
    """Coordinates scheduled training/release jobs and 5-minute batch prediction refresh jobs."""

    def __init__(
        self,
        *,
        cfg: MLRoutingSettings,
        registry: ModelRegistryManager,
        queue: TrafficJobQueue,
        batch_store: PredictionBatchStore,
        monitor: PredictionMonitor,
    ) -> None:
        self.cfg = cfg
        self.registry = registry
        self.queue = queue
        self.batch_store = batch_store
        self.monitor = monitor
        self._bg_tasks: list[asyncio.Task[None]] = []
        self._stopping = False

    def _load_active_dataset(self) -> ValidatedDataset:
        if self.cfg.ml_dataset_path:
            return load_telemetry_file(
                self.cfg.ml_dataset_path,
                is_synthetic=False,
                bucket_minutes=self.cfg.bucket_minutes,
            )
        if not self.cfg.allow_synthetic_sample_pipeline:
            raise RuntimeError(
                "ML_DATASET_PATH is unset and ALLOW_SYNTHETIC_SAMPLE_PIPELINE=false."
            )
        return generate_synthetic_telemetry(
            days=8,
            bucket_minutes=self.cfg.bucket_minutes,
            seed=self.cfg.random_seed,
        )

    def _sync_train_and_gate(self) -> dict[str, Any]:
        dataset = self._load_active_dataset()
        splits = prepare_chronological_splits(
            dataset,
            bucket_minutes=self.cfg.bucket_minutes,
            horizon_minutes=self.cfg.horizon_minutes,
            lookback_steps=self.cfg.lookback_steps,
        )
        lstm_hp = LSTMHyperparameters(
            seed=self.cfg.random_seed,
            cpu_threads=self.cfg.ml_cpu_threads,
        )
        xgb_hp = XGBoostHyperparameters(
            seed=self.cfg.random_seed,
            cpu_threads=self.cfg.ml_cpu_threads,
        )
        result = run_reproducible_training_pipeline(
            splits,
            lstm_params=lstm_hp,
            xgb_params=xgb_hp,
            device=self.cfg.compute_device,
        )
        manifest, gate_report = self.registry.register_and_gate(
            result,
            auto_promote_on_pass=True,
            min_relative_rmse_improvement=self.cfg.gate_min_relative_rmse_improvement,
            max_single_predict_ms=self.cfg.gate_max_single_predict_ms,
        )
        return {
            "bundle_version": manifest["bundle_version"],
            "status": manifest["status"],
            "gate_passed": gate_report.passed,
            "is_synthetic_data": result.is_synthetic_data,
            "dataset_version": result.dataset_version,
        }

    def _sync_batch_predict(self) -> dict[str, Any]:
        champion = self.registry.load_champion_bundle()
        if champion is None:
            raise RuntimeError("No promoted champion model available for batch prediction.")
        dataset = self._load_active_dataset()
        records = predict_for_segment_histories(
            champion,
            dataset.dataframe,
            staleness_ttl_seconds=self.cfg.prediction_staleness_ttl_seconds,
            monitor=self.monitor,
        )
        self.batch_store.put_many_sync_mirror(records)
        return {
            "bundle_version": champion.bundle_version,
            "segments_refreshed": len(records),
            "is_synthetic_data": champion.is_synthetic_data,
        }

    def enqueue_training_job(self) -> ScheduledJobStatus:
        return self.queue.submit_sync_callable("scheduled_train", self._sync_train_and_gate)

    def enqueue_batch_prediction_job(self) -> ScheduledJobStatus:
        return self.queue.submit_sync_callable("batch_predict", self._sync_batch_predict)

    async def start_background_loops(self) -> None:
        if not self.cfg.enable_background_scheduler:
            return
        self._stopping = False
        self._bg_tasks = [
            asyncio.create_task(self._periodic_batch_loop()),
            asyncio.create_task(self._periodic_train_loop()),
        ]

    async def stop_background_loops(self) -> None:
        self._stopping = True
        for task in self._bg_tasks:
            task.cancel()
        self._bg_tasks.clear()

    async def _periodic_batch_loop(self) -> None:
        while not self._stopping:
            try:
                job = self.enqueue_batch_prediction_job()
                await self.queue.wait_for_job(job.job_id)
                recs = list((await self.batch_store.get_forecasts()).values())
                if recs:
                    await self.batch_store.publish_batch(recs)
            except Exception as exc:
                logger.warning("Periodic batch prediction refresh skipped: %s", exc)
            await asyncio.sleep(self.cfg.batch_predict_interval_seconds)

    async def _periodic_train_loop(self) -> None:
        while not self._stopping:
            await asyncio.sleep(self.cfg.retrain_interval_seconds)
            try:
                job = self.enqueue_training_job()
                await self.queue.wait_for_job(job.job_id, timeout=600.0)
            except Exception as exc:
                logger.warning("Periodic scheduled training skipped: %s", exc)
