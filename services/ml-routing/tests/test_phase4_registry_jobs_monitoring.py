"""Tests for model registry SHA-256 checks, CI gates, queue caps, PSI drift, and ground truth."""

import asyncio
import time
from pathlib import Path

import fakeredis.aioredis
import pytest
from fastapi.testclient import TestClient

from routing.config import MLRoutingSettings
from routing.data.preprocessing import prepare_chronological_splits
from routing.data.synthetic import generate_synthetic_telemetry
from routing.jobs.queue import TrafficJobQueue, TrafficQueueFullError
from routing.jobs.scheduler import PredictionBatchStore
from routing.main import MLRoutingContainer, create_ml_routing_app
from routing.models.lstm_forecaster import LSTMHyperparameters
from routing.models.pipeline import run_reproducible_training_pipeline
from routing.models.xgboost_forecaster import XGBoostHyperparameters
from routing.monitoring.tracker import PredictionMonitor
from routing.registry.gates import verify_bundle_checksums
from routing.registry.manager import ModelRegistryManager


def test_registry_promotion_gate_rejection_and_checksum_tamper(tmp_path: Path) -> None:
    ds = generate_synthetic_telemetry(days=4, seed=42)
    splits = prepare_chronological_splits(ds)
    result = run_reproducible_training_pipeline(
        splits,
        lstm_params=LSTMHyperparameters(max_epochs=14, seed=42, cpu_threads=2),
        xgb_params=XGBoostHyperparameters(n_estimators=100, seed=42, cpu_threads=2),
    )

    reg = ModelRegistryManager(tmp_path / "reg")
    manifest_ok, gate_ok = reg.register_and_gate(result, version_tag="v-pass-1")
    assert gate_ok.passed is True
    assert manifest_ok["status"] == "champion"
    loaded = reg.load_champion_bundle()
    assert loaded is not None and loaded.bundle_version == "v-pass-1"

    # Simulate an uncompetitive model by demanding a 99% relative RMSE reduction gate
    manifest_bad, gate_bad = reg.register_and_gate(
        result,
        min_relative_rmse_improvement=0.99,
        version_tag="v-degraded-2",
    )
    assert gate_bad.passed is False
    assert manifest_bad["status"] == "rejected"
    # Active champion remains v-pass-1
    assert reg.list_registry_catalog()["champion_version"] == "v-pass-1"

    # Tampering with scaler.json must fail SHA-256 integrity check
    scaler_file = tmp_path / "reg" / "versions" / "v-pass-1" / "scaler.json"
    scaler_file.write_text('{"corrupted": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_bundle_checksums(tmp_path / "reg" / "versions" / "v-pass-1")


async def test_bounded_traffic_queue_backpressure() -> None:
    q = TrafficJobQueue(max_concurrent_jobs=1, max_queue_depth=1)

    def _slow_job() -> dict[str, object]:
        time.sleep(0.25)
        return {"ok": True}

    j1 = q.submit_sync_callable("batch_predict", _slow_job)
    await asyncio.sleep(0.03)
    j2 = q.submit_sync_callable("batch_predict", _slow_job)
    with pytest.raises(TrafficQueueFullError):
        q.submit_sync_callable("batch_predict", _slow_job)

    r1 = await q.wait_for_job(j1.job_id)
    r2 = await q.wait_for_job(j2.job_id)
    assert r1.status == "succeeded" and r2.status == "succeeded"
    assert q.rejected_total == 1


def test_api_online_prediction_psi_drift_and_ground_truth_reconciliation(tmp_path: Path) -> None:
    cfg = MLRoutingSettings(model_registry_dir=tmp_path / "api_reg")
    fake_redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    reg = ModelRegistryManager(cfg.model_registry_dir)
    store = PredictionBatchStore(redis_client=fake_redis, staleness_ttl_seconds=900)
    monitor = PredictionMonitor()

    # Bootstrap champion bundle
    ds = generate_synthetic_telemetry(days=3, seed=42)
    splits = prepare_chronological_splits(ds)
    res = run_reproducible_training_pipeline(
        splits,
        lstm_params=LSTMHyperparameters(max_epochs=8, seed=42, cpu_threads=2),
        xgb_params=XGBoostHyperparameters(n_estimators=60, seed=42, cpu_threads=2),
    )
    reg.register_and_gate(res, version_tag="v-api-champ")

    container = MLRoutingContainer(
        cfg=cfg,
        registry=reg,
        batch_store=store,
        monitor=monitor,
    )
    app = create_ml_routing_app(container)

    seg_hist = ds.dataframe[ds.dataframe["segment_id"] == "seg-mg-road-eb"].tail(12).copy()
    seg_hist["timestamp_utc"] = seg_hist["timestamp_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    with TestClient(app) as client:
        ready = client.get("/health/ready")
        assert ready.status_code == 200 and ready.json()["champion_version"] == "v-api-champ"

        # Online prediction call
        pred_resp = client.post(
            "/v1/predict/segments",
            json={"observations": seg_hist.to_dict(orient="records")},
        )
        assert pred_resp.status_code == 200
        pred_item = pred_resp.json()["predictions"][0]

        # Submit shifted/drifted observations (extreme low speeds + extreme flood ratio) >= 6 calls
        drifted = seg_hist.copy()
        drifted["speed_kph"] = 4.0
        drifted["cv_water_area_ratio"] = 0.92
        for _ in range(6):
            r = client.post(
                "/v1/predict/segments",
                json={"observations": drifted.to_dict(orient="records")},
            )
            assert r.status_code == 200

        # Reconcile delayed ground truth for two issued predictions
        all_latest = client.get("/v1/predictions/latest").json()["predictions"]
        gt1 = client.post(
            "/v1/predictions/ground-truth",
            json={
                "prediction_id": pred_item["prediction_id"],
                "actual_speed_kph": pred_item["predicted_speed_kph"] - 1.2,
                "actual_eta_multiplier": pred_item["predicted_eta_multiplier"] + 0.05,
            },
        )
        assert gt1.status_code == 200 and gt1.json()["matched"] is True

        second_pid = all_latest[0]["prediction_id"]
        client.post(
            "/v1/predictions/ground-truth",
            json={
                "prediction_id": second_pid,
                "actual_speed_kph": 25.0,
                "actual_eta_multiplier": 1.8,
            },
        )

        metrics = client.get("/v1/metrics").json()
        assert metrics["drift"]["status"] == "critical"
        assert metrics["drift"]["features"]["speed_kph"]["psi"] >= 0.25
        assert metrics["realized_quality"]["matched_speed_count"] >= 2
        assert metrics["realized_quality"]["speed_kph_metrics"]["mae"] >= 0.0

        prom = client.get("/metrics")
        assert prom.status_code == 200 and "mlrouting_requests_total" in prom.text
