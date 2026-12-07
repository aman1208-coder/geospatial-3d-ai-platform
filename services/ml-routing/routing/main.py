"""Phase 4 Predictive Intelligence & Smart Routing microservice (`ml-routing`)."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Response, status
from fastapi.responses import PlainTextResponse

from routing import __version__
from routing.config import MLRoutingSettings, settings
from routing.data.schema import (
    SYNTHETIC_DATA_WARNING,
    TelemetryValidationError,
    describe_data_dictionary,
    validate_telemetry_dataframe,
)
from routing.engine.smart_scorer import SmartRouteScorer
from routing.jobs.queue import TrafficJobQueue, TrafficQueueFullError
from routing.jobs.scheduler import (
    PredictionBatchStore,
    PredictiveRoutingScheduler,
    predict_for_segment_histories,
)
from routing.monitoring.tracker import PredictionMonitor
from routing.registry.manager import ModelRegistryManager
from routing.schemas import (
    GroundTruthFeedbackRequest,
    JobTriggerRequest,
    OnlinePredictRequest,
    OnlinePredictResponse,
    RegistryCatalogResponse,
    SegmentForecastItem,
    SmartRouteScoreRequest,
    SmartRouteScoreResponse,
)


class MLRoutingContainer:
    """Holds injectable service components for clean production lifespans and unit tests."""

    def __init__(
        self,
        *,
        cfg: MLRoutingSettings | None = None,
        registry: ModelRegistryManager | None = None,
        batch_store: PredictionBatchStore | None = None,
        queue: TrafficJobQueue | None = None,
        monitor: PredictionMonitor | None = None,
        scorer: SmartRouteScorer | None = None,
    ) -> None:
        self.cfg = cfg or settings
        self.registry = registry or ModelRegistryManager(
            self.cfg.model_registry_dir,
            mlflow_enabled=self.cfg.mlflow_enabled,
            mlflow_tracking_uri=self.cfg.mlflow_tracking_uri,
            mlflow_experiment_name=self.cfg.mlflow_experiment_name,
            device=self.cfg.compute_device,
        )
        self.batch_store = batch_store or PredictionBatchStore(
            redis_url=self.cfg.redis_url,
            staleness_ttl_seconds=self.cfg.prediction_staleness_ttl_seconds,
        )
        self.queue = queue or TrafficJobQueue(
            max_concurrent_jobs=self.cfg.ml_max_concurrent_jobs,
            max_queue_depth=self.cfg.ml_max_queue_depth,
        )
        self.monitor = monitor or PredictionMonitor(
            psi_warning_threshold=self.cfg.drift_psi_warning_threshold,
            psi_critical_threshold=self.cfg.drift_psi_critical_threshold,
        )
        self.scorer = scorer or SmartRouteScorer(
            corridor_buffer_meters=self.cfg.smart_routing_corridor_buffer_meters,
            min_segment_coverage=self.cfg.smart_routing_min_segment_coverage,
            staleness_ttl_seconds=self.cfg.prediction_staleness_ttl_seconds,
            default_risk_weight=self.cfg.smart_routing_risk_weight,
        )
        self.scheduler = PredictiveRoutingScheduler(
            cfg=self.cfg,
            registry=self.registry,
            queue=self.queue,
            batch_store=self.batch_store,
            monitor=self.monitor,
        )


_default_container: MLRoutingContainer | None = None


def get_container() -> MLRoutingContainer:
    global _default_container
    if _default_container is None:
        _default_container = MLRoutingContainer()
    return _default_container


def create_ml_routing_app(container: MLRoutingContainer | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
        c = container or get_container()
        await c.scheduler.start_background_loops()
        yield
        await c.scheduler.stop_background_loops()
        await c.batch_store.close()

    application = FastAPI(
        title="Geospatial Platform - ML Predictive Routing Service",
        version=__version__,
        description=(
            "Phase 4 Predictive Intelligence service providing leakage-free LSTM & XGBoost "
            "traffic forecasts, model registry/CI gates, drift/quality monitoring, and "
            "explicit Smart Routing scoring."
        ),
        lifespan=lifespan,
    )

    if container is not None:
        application.dependency_overrides[get_container] = lambda: container

    @application.get("/health", tags=["system"])
    async def healthcheck() -> dict[str, str]:
        return {"status": "ok", "service": "ml-routing", "version": __version__}

    @application.get("/health/ready", tags=["system"])
    async def readiness(
        response: Response,
        c: MLRoutingContainer = Depends(get_container),
    ) -> dict[str, Any]:
        champ = c.registry.load_champion_bundle()
        if champ is None:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            return {
                "ready": False,
                "reason": "no_promoted_champion_model",
                "service": "ml-routing",
            }
        return {
            "ready": True,
            "service": "ml-routing",
            "champion_version": champ.bundle_version,
            "is_synthetic_data": champ.is_synthetic_data,
            "horizon_minutes": champ.horizon_minutes,
        }

    @application.get("/v1/data-dictionary", tags=["data"])
    async def data_dictionary() -> dict[str, Any]:
        return describe_data_dictionary()

    @application.get("/v1/models", response_model=RegistryCatalogResponse, tags=["registry"])
    async def list_models(
        c: MLRoutingContainer = Depends(get_container),
    ) -> RegistryCatalogResponse:
        idx = c.registry.list_registry_catalog()
        champ = c.registry.load_champion_bundle()
        return RegistryCatalogResponse(
            champion_version=idx.get("champion_version"),
            champion_manifest=champ.manifest if champ else None,
            versions=idx.get("versions", []),
        )

    @application.post(
        "/v1/predict/segments",
        response_model=OnlinePredictResponse,
        tags=["predictions"],
    )
    async def predict_segments(
        payload: OnlinePredictRequest,
        c: MLRoutingContainer = Depends(get_container),
    ) -> OnlinePredictResponse:
        champ = c.registry.load_champion_bundle()
        if champ is None:
            c.monitor.record_prediction_call(latency_ms=0.0, failed=True)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No promoted champion model available in registry.",
            )

        raw_df = pd.DataFrame([item.model_dump() for item in payload.observations])
        try:
            validated = validate_telemetry_dataframe(
                raw_df,
                is_synthetic=champ.is_synthetic_data,
                bucket_minutes=champ.bucket_minutes,
            )
        except TelemetryValidationError as exc:
            c.monitor.record_prediction_call(latency_ms=0.0, failed=True)
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc

        records = predict_for_segment_histories(
            champ,
            validated.dataframe,
            staleness_ttl_seconds=c.cfg.prediction_staleness_ttl_seconds,
            monitor=c.monitor,
        )
        if not records:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"At least {champ.lookback_steps} contiguous steps per segment required.",
            )
        await c.batch_store.publish_batch(records)

        now_utc = datetime.now(UTC)
        items = [
            SegmentForecastItem(
                **rec.to_dict(),
                is_stale=rec.is_stale(c.cfg.prediction_staleness_ttl_seconds, now_utc),
                age_seconds=round(rec.age_seconds(now_utc), 2),
            )
            for rec in records
        ]
        return OnlinePredictResponse(
            bundle_version=champ.bundle_version,
            is_synthetic_data=champ.is_synthetic_data,
            horizon_minutes=champ.horizon_minutes,
            count=len(items),
            predictions=items,
            warning=SYNTHETIC_DATA_WARNING if champ.is_synthetic_data else None,
        )

    @application.get("/v1/predictions/latest", tags=["predictions"])
    async def latest_batch_predictions(
        c: MLRoutingContainer = Depends(get_container),
    ) -> dict[str, Any]:
        forecasts = await c.batch_store.get_forecasts()
        now_utc = datetime.now(UTC)
        items = [
            SegmentForecastItem(
                **rec.to_dict(),
                is_stale=rec.is_stale(c.cfg.prediction_staleness_ttl_seconds, now_utc),
                age_seconds=round(rec.age_seconds(now_utc), 2),
            ).model_dump()
            for rec in forecasts.values()
        ]
        return {
            "count": len(items),
            "staleness_ttl_seconds": c.cfg.prediction_staleness_ttl_seconds,
            "predictions": items,
        }

    @application.post(
        "/v1/smart-route/score",
        response_model=SmartRouteScoreResponse,
        tags=["smart-routing"],
    )
    async def score_smart_route(
        payload: SmartRouteScoreRequest,
        c: MLRoutingContainer = Depends(get_container),
    ) -> SmartRouteScoreResponse:
        champ = c.registry.load_champion_bundle()
        forecasts = await c.batch_store.get_forecasts()
        scored_resp = c.scorer.score_candidates(
            objective=payload.objective,
            candidates=payload.candidates,
            forecasts=forecasts,
            champion_version=champ.bundle_version if champ else None,
            is_synthetic_data=champ.is_synthetic_data if champ else False,
            horizon_minutes=champ.horizon_minutes if champ else c.cfg.horizon_minutes,
            risk_weight=payload.risk_weight,
        )
        if scored_resp.fallback_recommended:
            c.monitor.fallbacks_signaled_total += 1
        return scored_resp

    @application.post("/v1/predictions/ground-truth", tags=["monitoring"])
    async def submit_ground_truth(
        payload: GroundTruthFeedbackRequest,
        c: MLRoutingContainer = Depends(get_container),
    ) -> dict[str, Any]:
        if payload.actual_speed_kph is None and payload.actual_eta_multiplier is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Provide actual_speed_kph and/or actual_eta_multiplier.",
            )
        return c.monitor.reconcile_ground_truth(
            actual_speed_kph=payload.actual_speed_kph,
            actual_eta_multiplier=payload.actual_eta_multiplier,
            prediction_id=payload.prediction_id,
            segment_id=payload.segment_id,
            target_timestamp_utc=payload.target_timestamp_utc,
        )

    @application.post("/v1/jobs/trigger", status_code=status.HTTP_202_ACCEPTED, tags=["jobs"])
    async def trigger_job(
        payload: JobTriggerRequest,
        c: MLRoutingContainer = Depends(get_container),
    ) -> dict[str, Any]:
        try:
            if payload.job_type == "scheduled_train":
                job = c.scheduler.enqueue_training_job()
            else:
                job = c.scheduler.enqueue_batch_prediction_job()
        except TrafficQueueFullError as exc:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=str(exc),
            ) from exc

        if payload.wait_for_completion:
            job = await c.queue.wait_for_job(job.job_id)
            if job.status == "succeeded" and payload.job_type == "batch_predict":
                recs = list((await c.batch_store.get_forecasts()).values())
                if recs:
                    await c.batch_store.publish_batch(recs)
        return job.to_dict()

    @application.get("/v1/jobs/{job_id}", tags=["jobs"])
    async def get_job_status(
        job_id: str,
        c: MLRoutingContainer = Depends(get_container),
    ) -> dict[str, Any]:
        job = c.queue.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
        return job.to_dict()

    @application.get("/v1/metrics", tags=["monitoring"])
    async def json_metrics(c: MLRoutingContainer = Depends(get_container)) -> dict[str, Any]:
        champ = c.registry.load_champion_bundle()
        return {
            "service": "ml-routing",
            "champion_version": champ.bundle_version if champ else None,
            "is_synthetic_data": champ.is_synthetic_data if champ else None,
            **c.monitor.snapshot(
                reference_quantiles=champ.reference_quantiles if champ else None,
                reference_stats=champ.reference_stats if champ else None,
                queue_stats=c.queue.stats(),
            ),
        }

    @application.get("/metrics", response_class=PlainTextResponse, tags=["monitoring"])
    async def prometheus_metrics(c: MLRoutingContainer = Depends(get_container)) -> str:
        champ = c.registry.load_champion_bundle()
        snap = c.monitor.snapshot(
            reference_quantiles=champ.reference_quantiles if champ else None,
            reference_stats=champ.reference_stats if champ else None,
            queue_stats=c.queue.stats(),
        )
        q = snap["traffic_queue"]
        lines = [
            "# HELP mlrouting_requests_total Total prediction requests processed.",
            "# TYPE mlrouting_requests_total counter",
            f"mlrouting_requests_total {snap['requests_total']}",
            "# HELP mlrouting_failures_total Total failed prediction calls.",
            "# TYPE mlrouting_failures_total counter",
            f"mlrouting_failures_total {snap['failures_total']}",
            "# HELP mlrouting_fallbacks_signaled_total Total smart-routing fallback signals.",
            "# TYPE mlrouting_fallbacks_signaled_total counter",
            f"mlrouting_fallbacks_signaled_total {snap['fallbacks_signaled_total']}",
            "# HELP mlrouting_latency_p95_ms Sliding-window p95 prediction latency in ms.",
            "# TYPE mlrouting_latency_p95_ms gauge",
            f"mlrouting_latency_p95_ms {snap['latency_ms']['p95']}",
            "# HELP mlrouting_queue_queued_jobs Jobs currently queued in TrafficJobQueue.",
            "# TYPE mlrouting_queue_queued_jobs gauge",
            f"mlrouting_queue_queued_jobs {q.get('queued_jobs', 0)}",
            "# HELP mlrouting_queue_running_jobs Jobs currently running in TrafficJobQueue.",
            "# TYPE mlrouting_queue_running_jobs gauge",
            f"mlrouting_queue_running_jobs {q.get('running_jobs', 0)}",
        ]
        return "\n".join(lines) + "\n"

    return application


app = create_ml_routing_app()
