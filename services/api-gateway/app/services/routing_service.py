"""Routing orchestration with OSRM, Phase 4 Smart Routing scoring, and deterministic fallback."""

import logging
import uuid
from typing import Any

from app.clients.redis_client import CacheManager
from app.clients.routing.base import RoutingProviderProtocol
from app.clients.routing.mock_adapter import DevMockRoutingAdapter
from app.clients.smart_routing_client import SmartRoutingClient, smart_routing_client
from app.config import settings
from app.core.exceptions import NotFoundError, UpstreamUnavailableError
from app.db.models.user import User, UserRole
from app.repositories.route_repo import SavedRouteRecord, SavedRouteRepositoryProtocol
from app.schemas.routing import (
    SMART_ROUTE_OBJECTIVES,
    RouteComputeRequest,
    RouteComputeResponse,
    SavedRouteCreateRequest,
    SavedRouteResponse,
    SmartPredictionTrace,
)

logger = logging.getLogger(__name__)


def saved_record_to_response(rec: SavedRouteRecord) -> SavedRouteResponse:
    return SavedRouteResponse(
        id=rec.id,
        user_id=rec.user_id,
        name=rec.name,
        profile=rec.profile,  # type: ignore[arg-type]
        objective=rec.objective,  # type: ignore[arg-type]
        origin=rec.origin,
        destination=rec.destination,
        waypoints=rec.waypoints,
        geometry=rec.geometry,
        distance_meters=rec.distance_meters,
        duration_seconds=rec.duration_seconds,
        provider=rec.provider,
        is_mock=rec.is_mock,
        created_at=rec.created_at,
    )


class RoutingService:
    def __init__(
        self,
        *,
        primary_provider: RoutingProviderProtocol,
        cache: CacheManager,
        route_repo: SavedRouteRepositoryProtocol,
        smart_client: SmartRoutingClient | None = None,
        allow_dev_mock: bool | None = None,
        force_mock: bool | None = None,
    ) -> None:
        self._primary = primary_provider
        self._mock = DevMockRoutingAdapter()
        self._cache = cache
        self._repo = route_repo
        self._smart_client = smart_client or smart_routing_client
        self._allow_dev_mock = (
            settings.routing_allow_dev_mock if allow_dev_mock is None else allow_dev_mock
        )
        self._force_mock = (
            (settings.routing_provider == "mock") if force_mock is None else force_mock
        )

    async def _obtain_candidates(self, payload: RouteComputeRequest) -> list[RouteComputeResponse]:
        if self._force_mock:
            return await self._mock.compute_candidate_routes(payload)

        cand_fn = getattr(self._primary, "compute_candidate_routes", None)
        try:
            if callable(cand_fn):
                res: list[RouteComputeResponse] = await cand_fn(payload)
                return res
            return [await self._primary.compute_route(payload)]
        except UpstreamUnavailableError:
            if self._allow_dev_mock and settings.environment in ("development", "test"):
                logger.warning(
                    "Primary routing provider '%s' unavailable; using DevMockRoutingAdapter.",
                    self._primary.provider_name,
                )
                return await self._mock.compute_candidate_routes(payload)
            raise

    @staticmethod
    def _build_baseline_fallback(
        candidates: list[RouteComputeResponse],
        *,
        requested_objective: str,
        reason: str,
    ) -> RouteComputeResponse:
        baseline = min(candidates, key=lambda c: c.duration_seconds)
        fallback_note = (
            f"SMART_ROUTING_FALLBACK ({reason}): Reverted deterministically to Phase 1 "
            f"baseline fastest route ({baseline.duration_seconds:.1f}s)."
        )
        combined_warn = (
            f"{baseline.warning} | {fallback_note}" if baseline.warning else fallback_note
        )
        return baseline.model_copy(
            update={
                "objective": requested_objective,
                "baseline_duration_seconds": baseline.duration_seconds,
                "predicted_duration_seconds": None,
                "weighted_objective_cost": None,
                "fallback_used": True,
                "fallback_reason": reason,
                "prediction_trace": None,
                "warning": combined_warn,
            }
        )

    async def _compute_smart_route(
        self,
        payload: RouteComputeRequest,
    ) -> RouteComputeResponse:
        candidates = await self._obtain_candidates(payload)
        cand_map: dict[str, RouteComputeResponse] = {}
        scoring_inputs: list[dict[str, Any]] = []

        for idx, cand in enumerate(candidates):
            cid = f"cand-{idx}"
            cand_map[cid] = cand
            scoring_inputs.append(
                {
                    "candidate_id": cid,
                    "geometry": cand.geometry.model_dump(),
                    "distance_meters": cand.distance_meters,
                    "base_duration_seconds": cand.duration_seconds,
                }
            )

        try:
            score_resp = await self._smart_client.score_candidate_routes(
                objective=payload.objective,
                candidates=scoring_inputs,
                risk_weight=payload.risk_weight,
            )
        except UpstreamUnavailableError as exc:
            logger.warning("Smart routing service unavailable (%s); falling back to Phase 1.", exc)
            return self._build_baseline_fallback(
                candidates,
                requested_objective=payload.objective,
                reason="ml_service_unavailable",
            )

        if score_resp.get("fallback_recommended", True):
            reason = str(score_resp.get("fallback_reason") or "predictions_unavailable")
            return self._build_baseline_fallback(
                candidates,
                requested_objective=payload.objective,
                reason=reason,
            )

        selected_id = str(score_resp.get("selected_candidate_id") or "")
        if selected_id not in cand_map:
            return self._build_baseline_fallback(
                candidates,
                requested_objective=payload.objective,
                reason="invalid_candidate_selection",
            )

        chosen_route = cand_map[selected_id]
        scored_items = {
            str(item["candidate_id"]): item for item in (score_resp.get("scored_candidates") or [])
        }
        win_meta = scored_items.get(selected_id, {})

        pred_dur = round(
            float(win_meta.get("predicted_duration_seconds", chosen_route.duration_seconds)), 2
        )
        base_dur = round(
            float(win_meta.get("base_duration_seconds", chosen_route.duration_seconds)), 2
        )
        obj_cost = round(float(win_meta.get("weighted_objective_cost", pred_dur)), 2)

        trace = SmartPredictionTrace(
            bundle_version=str(score_resp.get("bundle_version") or "unknown"),
            is_synthetic_data=bool(score_resp.get("is_synthetic_data", False)),
            horizon_minutes=int(score_resp.get("horizon_minutes", 15)),
            risk_weight_applied=float(score_resp.get("risk_weight_applied", 0.35)),
            mean_eta_multiplier=float(win_meta.get("mean_eta_multiplier", 1.0)),
            mean_hazard_risk=float(win_meta.get("mean_hazard_risk", 0.0)),
            coverage_ratio=float(win_meta.get("coverage_ratio", 0.0)),
            matched_segments=list(win_meta.get("matched_segments") or []),
            max_prediction_age_seconds=float(score_resp.get("max_prediction_age_seconds", 0.0)),
        )

        warnings = [w for w in (chosen_route.warning, score_resp.get("warning")) if w]
        return chosen_route.model_copy(
            update={
                "objective": payload.objective,
                "duration_seconds": pred_dur,
                "baseline_duration_seconds": base_dur,
                "predicted_duration_seconds": pred_dur,
                "weighted_objective_cost": obj_cost,
                "fallback_used": False,
                "fallback_reason": None,
                "prediction_trace": trace,
                "provider": f"{chosen_route.provider}+ml-routing",
                "warning": " | ".join(warnings) if warnings else None,
            }
        )

    async def compute_route(self, payload: RouteComputeRequest) -> RouteComputeResponse:
        if payload.objective in SMART_ROUTE_OBJECTIVES:
            return await self._compute_smart_route(payload)

        if self._force_mock:
            return await self._mock.compute_route(payload)

        cache_params = payload.model_dump(mode="json")
        cache_key = await self._cache.build_public_key(
            f"route:{self._primary.provider_name}", cache_params
        )
        cached = await self._cache.get_json(cache_key)
        if isinstance(cached, dict):
            cached["cached"] = True
            return RouteComputeResponse.model_validate(cached)

        try:
            computed = await self._primary.compute_route(payload)
        except UpstreamUnavailableError:
            if self._allow_dev_mock and settings.environment in ("development", "test"):
                logger.warning(
                    "Primary routing provider '%s' unavailable; using DevMockRoutingAdapter.",
                    self._primary.provider_name,
                )
                return await self._mock.compute_route(payload)
            raise

        await self._cache.set_json(
            cache_key,
            computed.model_dump(mode="json"),
            ttl_seconds=settings.cache_route_ttl_seconds,
        )
        return computed

    async def list_saved_routes(self, actor: User) -> list[SavedRouteResponse]:
        cache_key = await self._cache.build_user_key(actor.id, "saved_routes", {})
        cached = await self._cache.get_json(cache_key)
        if isinstance(cached, list):
            return [SavedRouteResponse.model_validate(item) for item in cached]

        rows = await self._repo.list_for_user(actor.id)
        items = [saved_record_to_response(r) for r in rows]
        await self._cache.set_json(
            cache_key,
            [it.model_dump(mode="json") for it in items],
            ttl_seconds=60,
        )
        return items

    async def save_computed_route(
        self, payload: SavedRouteCreateRequest, actor: User
    ) -> SavedRouteResponse:
        computed = await self.compute_route(payload.route_request)
        record = await self._repo.create(
            user_id=actor.id,
            name=payload.name,
            profile=computed.profile,
            objective=computed.objective,
            origin=computed.origin,
            destination=computed.destination,
            waypoints=computed.waypoints,
            geometry=computed.geometry.model_dump(),
            distance_meters=computed.distance_meters,
            duration_seconds=computed.duration_seconds,
            provider=computed.provider,
            is_mock=computed.is_mock,
        )
        await self._cache.bump_user_namespace(actor.id, "saved_routes")
        return saved_record_to_response(record)

    async def delete_saved_route(self, route_id: uuid.UUID, actor: User) -> None:
        existing = await self._repo.get_by_id(route_id)
        if existing is None:
            raise NotFoundError(f"Saved route '{route_id}' was not found.")
        if existing.user_id != actor.id and actor.role != UserRole.ADMIN.value:
            raise NotFoundError(f"Saved route '{route_id}' was not found.")
        await self._repo.delete(route_id)
        await self._cache.bump_user_namespace(existing.user_id, "saved_routes")
