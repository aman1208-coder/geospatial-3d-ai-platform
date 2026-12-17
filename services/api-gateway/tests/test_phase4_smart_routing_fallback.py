"""Gateway Phase 4 Smart Routing tests: predictive selection and deterministic fallback."""

import httpx

from app.api.v1.routing import get_routing_provider, get_smart_routing_client
from app.clients.routing.osrm_adapter import OSRMRoutingAdapter
from app.clients.smart_routing_client import SmartRoutingClient
from app.core.security import hash_password
from tests.conftest import TestContext


def _two_route_osrm_transport() -> httpx.MockTransport:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "code": "Ok",
                "routes": [
                    {
                        # Baseline fastest candidate (180s free-flow), congested under ML
                        "distance": 1850.0,
                        "duration": 180.0,
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [[77.5946, 12.9756], [77.6112, 12.9744]],
                        },
                        "legs": [
                            {
                                "steps": [
                                    {
                                        "distance": 1850.0,
                                        "duration": 180.0,
                                        "name": "MG Road",
                                        "maneuver": {"type": "depart"},
                                    }
                                ]
                            }
                        ],
                    },
                    {
                        # Slower baseline (210s free-flow), uncongested under ML (225s vs 360s)
                        "distance": 2100.0,
                        "duration": 210.0,
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [
                                [77.5946, 12.9756],
                                [77.6060, 12.9675],
                                [77.6112, 12.9744],
                            ],
                        },
                        "legs": [
                            {
                                "steps": [
                                    {
                                        "distance": 2100.0,
                                        "duration": 210.0,
                                        "name": "Residency Bypass",
                                        "maneuver": {"type": "depart"},
                                    }
                                ]
                            }
                        ],
                    },
                ],
            },
        )

    return httpx.MockTransport(handler)


async def test_smart_routing_selection_and_deterministic_fallbacks(ctx: TestContext) -> None:
    osrm_client = httpx.AsyncClient(transport=_two_route_osrm_transport())
    osrm_adapter = OSRMRoutingAdapter(base_url="http://osrm-test", http_client=osrm_client)

    ml_mode = {"state": "healthy"}

    def ml_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/metrics":
            return httpx.Response(
                200,
                json={
                    "service": "ml-routing",
                    "champion_version": "v-20261207",
                    "drift": {"status": "healthy"},
                },
            )
        mode = ml_mode["state"]
        if mode == "outage":
            return httpx.Response(503, json={"detail": "ML worker restarting"})
        if mode == "stale":
            return httpx.Response(
                200,
                json={
                    "objective": "lowest_predicted_eta",
                    "risk_weight_applied": 0.35,
                    "fallback_recommended": True,
                    "fallback_reason": "stale_predictions",
                    "bundle_version": "v-20261207",
                },
            )
        if mode == "missing":
            return httpx.Response(
                200,
                json={
                    "objective": "lowest_predicted_eta",
                    "risk_weight_applied": 0.35,
                    "fallback_recommended": True,
                    "fallback_reason": "insufficient_segment_coverage",
                    "bundle_version": "v-20261207",
                },
            )
        # Healthy mode: cand-1 (Residency Bypass, 225s) beats cand-0 (MG Road, 360s)
        return httpx.Response(
            200,
            json={
                "objective": "balanced_eta_risk",
                "risk_weight_applied": 0.4,
                "fallback_recommended": False,
                "fallback_reason": None,
                "selected_candidate_id": "cand-1",
                "bundle_version": "v-20261207",
                "is_synthetic_data": True,
                "horizon_minutes": 15,
                "max_prediction_age_seconds": 35.0,
                "scored_candidates": [
                    {
                        "candidate_id": "cand-0",
                        "base_duration_seconds": 180.0,
                        "predicted_duration_seconds": 360.0,
                        "weighted_objective_cost": 432.0,
                        "mean_eta_multiplier": 2.0,
                        "mean_hazard_risk": 0.5,
                        "matched_segments": ["seg-mg-road-eb"],
                        "coverage_ratio": 0.95,
                    },
                    {
                        "candidate_id": "cand-1",
                        "base_duration_seconds": 210.0,
                        "predicted_duration_seconds": 225.0,
                        "weighted_objective_cost": 234.0,
                        "mean_eta_multiplier": 1.07,
                        "mean_hazard_risk": 0.1,
                        "matched_segments": ["seg-residency-bypass-eb"],
                        "coverage_ratio": 0.90,
                    },
                ],
                "warning": "SYNTHETIC_SAMPLE_PIPELINE_ONLY",
            },
        )

    ml_http = httpx.AsyncClient(transport=httpx.MockTransport(ml_handler))
    smart_client = SmartRoutingClient(base_url="http://ml-routing-test", http_client=ml_http)

    ctx.app.dependency_overrides[get_routing_provider] = lambda: osrm_adapter
    ctx.app.dependency_overrides[get_smart_routing_client] = lambda: smart_client

    req_body = {
        "origin": {"lon": 77.5946, "lat": 12.9756},
        "destination": {"lon": 77.6112, "lat": 12.9744},
        "profile": "driving",
        "objective": "balanced_eta_risk",
        "risk_weight": 0.4,
    }

    try:
        # 1. Healthy smart prediction selects cand-1 (2100m, 225s predicted ETA)
        r_ok = ctx.client.post("/api/v1/routing/compute", json=req_body)
        assert r_ok.status_code == 200
        body_ok = r_ok.json()
        assert body_ok["fallback_used"] is False
        assert body_ok["provider"] == "osrm+ml-routing"
        assert body_ok["distance_meters"] == 2100.0
        assert body_ok["duration_seconds"] == 225.0
        assert body_ok["baseline_duration_seconds"] == 210.0
        assert body_ok["prediction_trace"]["bundle_version"] == "v-20261207"

        # 2. Stale predictions (>15m TTL) deterministically revert to Phase 1 cand-0 (1850m, 180s)
        ml_mode["state"] = "stale"
        r_stale = ctx.client.post("/api/v1/routing/compute", json=req_body)
        assert r_stale.status_code == 200
        body_stale = r_stale.json()
        assert body_stale["fallback_used"] is True
        assert body_stale["fallback_reason"] == "stale_predictions"
        assert body_stale["distance_meters"] == 1850.0
        assert body_stale["duration_seconds"] == 180.0

        # 3. Missing corridor coverage deterministically reverts to Phase 1 baseline cand-0
        ml_mode["state"] = "missing"
        r_miss = ctx.client.post("/api/v1/routing/compute", json=req_body)
        assert r_miss.status_code == 200
        assert r_miss.json()["fallback_used"] is True
        assert r_miss.json()["fallback_reason"] == "insufficient_segment_coverage"

        # 4. ML microservice 503 outage deterministically reverts to Phase 1 baseline cand-0
        ml_mode["state"] = "outage"
        r_out = ctx.client.post("/api/v1/routing/compute", json=req_body)
        assert r_out.status_code == 200
        assert r_out.json()["fallback_used"] is True
        assert r_out.json()["fallback_reason"] == "ml_service_unavailable"
        assert r_out.json()["distance_meters"] == 1850.0

        # 5. User can save a smart route & Admin can query /api/v1/routing/ml-status
        ml_mode["state"] = "healthy"
        await smart_client.breaker.record_success()

        reg = ctx.client.post(
            "/api/v1/auth/register",
            json={
                "email": "smartdriver@example.com",
                "password": "StrongPassword123!",
                "full_name": "Smart Driver",
            },
        ).json()
        user_hdrs = {"Authorization": f"Bearer {reg['access_token']}"}
        saved = ctx.client.post(
            "/api/v1/routing/saved",
            json={"name": "Commute Smart Bypass", "route_request": req_body},
            headers=user_hdrs,
        )
        assert saved.status_code == 201
        assert saved.json()["objective"] == "balanced_eta_risk"

        # Non-admin rejected from /ml-status
        assert ctx.client.get("/api/v1/routing/ml-status", headers=user_hdrs).status_code == 403

        await ctx.user_repo.create(
            email="mladmin@example.com",
            hashed_password=hash_password("AdminPass123!"),
            full_name="ML Admin",
            role="admin",
        )
        adm_tok = ctx.client.post(
            "/api/v1/auth/login",
            json={"email": "mladmin@example.com", "password": "AdminPass123!"},
        ).json()["access_token"]
        ml_stat = ctx.client.get(
            "/api/v1/routing/ml-status",
            headers={"Authorization": f"Bearer {adm_tok}"},
        )
        assert ml_stat.status_code == 200
        assert ml_stat.json()["ml_routing"]["champion_version"] == "v-20261207"
    finally:
        ctx.app.dependency_overrides.pop(get_routing_provider, None)
        ctx.app.dependency_overrides.pop(get_smart_routing_client, None)
        await osrm_client.aclose()
        await ml_http.aclose()
