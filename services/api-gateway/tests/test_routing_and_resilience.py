"""Tests for OSRM routing adapter, DevMock fallback, saved routes, and 503 circuit breakers."""

import httpx
from elastic_transport import ConnectionError as ESConnectionError

from app.api.v1.routing import get_routing_provider, get_routing_service
from app.api.v1.search import get_search_backend
from app.clients.es_client import ElasticsearchSearchManager
from app.clients.routing.osrm_adapter import OSRMRoutingAdapter
from app.services.routing_service import RoutingService
from tests.conftest import TestContext


def _build_mock_osrm_adapter() -> OSRMRoutingAdapter:
    def handler(request: httpx.Request) -> httpx.Response:
        assert "/route/v1/" in request.url.path
        return httpx.Response(
            200,
            json={
                "code": "Ok",
                "routes": [
                    {
                        "distance": 4200.0,
                        "duration": 380.0,
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [
                                [77.5946, 12.9716],
                                [77.6050, 12.9750],
                                [77.6197, 12.9738],
                            ],
                        },
                        "legs": [
                            {
                                "steps": [
                                    {
                                        "distance": 4200.0,
                                        "duration": 380.0,
                                        "name": "MG Road",
                                        "maneuver": {"type": "depart", "modifier": "east"},
                                    }
                                ]
                            }
                        ],
                    },
                    {
                        "distance": 3600.0,
                        "duration": 460.0,
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [[77.5946, 12.9716], [77.6197, 12.9738]],
                        },
                        "legs": [],
                    },
                ],
            },
        )

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    return OSRMRoutingAdapter(base_url="http://osrm.local", http_client=client)


def test_osrm_adapter_selects_fastest_vs_shortest_and_caches(ctx: TestContext) -> None:
    osrm = _build_mock_osrm_adapter()
    ctx.app.dependency_overrides[get_routing_provider] = lambda: osrm

    fastest = ctx.client.post(
        "/api/v1/routing/compute",
        json={
            "origin": {"lon": 77.5946, "lat": 12.9716},
            "destination": {"lon": 77.6197, "lat": 12.9738},
            "profile": "driving",
            "objective": "fastest",
        },
    )
    assert fastest.status_code == 200
    f_body = fastest.json()
    assert f_body["provider"] == "osrm"
    assert f_body["is_mock"] is False
    assert f_body["duration_seconds"] == 380.0
    assert f_body["cached"] is False

    # Second identical call hits Redis route cache
    fastest_cached = ctx.client.post(
        "/api/v1/routing/compute",
        json={
            "origin": {"lon": 77.5946, "lat": 12.9716},
            "destination": {"lon": 77.6197, "lat": 12.9738},
            "profile": "driving",
            "objective": "fastest",
        },
    )
    assert fastest_cached.json()["cached"] is True

    # Shortest objective picks the shorter 3600m alternative
    shortest = ctx.client.post(
        "/api/v1/routing/compute",
        json={
            "origin": {"lon": 77.5946, "lat": 12.9716},
            "destination": {"lon": 77.6197, "lat": 12.9738},
            "profile": "driving",
            "objective": "shortest",
        },
    )
    assert shortest.status_code == 200
    assert shortest.json()["distance_meters"] == 3600.0


def test_osrm_unavailability_falls_back_to_explicit_mock_only_when_allowed(
    ctx: TestContext,
) -> None:
    def failing_handler(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("OSRM container offline")

    down_osrm = OSRMRoutingAdapter(
        base_url="http://osrm.down",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(failing_handler)),
    )

    # 1. With allow_dev_mock=True: returns DevMockRoutingAdapter with warning & is_mock=True
    ctx.app.dependency_overrides[get_routing_service] = lambda: RoutingService(
        primary_provider=down_osrm,
        cache=ctx.cache,
        route_repo=ctx.route_repo,
        allow_dev_mock=True,
        force_mock=False,
    )
    mock_resp = ctx.client.post(
        "/api/v1/routing/compute",
        json={
            "origin": {"lon": 77.5946, "lat": 12.9716},
            "destination": {"lon": 77.6197, "lat": 12.9738},
            "profile": "walking",
            "objective": "fastest",
        },
    )
    assert mock_resp.status_code == 200
    m_body = mock_resp.json()
    assert m_body["is_mock"] is True
    assert m_body["provider"] == "dev-mock-geodesic"
    assert "LOCAL DEV MOCK ADAPTER" in m_body["warning"]

    # 2. With allow_dev_mock=False: returns structured 503 Service Unavailable with Retry-After
    down_osrm.breaker.reset()
    ctx.app.dependency_overrides[get_routing_service] = lambda: RoutingService(
        primary_provider=down_osrm,
        cache=ctx.cache,
        route_repo=ctx.route_repo,
        allow_dev_mock=False,
        force_mock=False,
    )
    err_resp = ctx.client.post(
        "/api/v1/routing/compute",
        json={
            "origin": {"lon": 77.5946, "lat": 12.9716},
            "destination": {"lon": 77.6197, "lat": 12.9738},
            "profile": "driving",
            "objective": "fastest",
        },
    )
    assert err_resp.status_code == 503
    assert "Retry-After" in err_resp.headers
    assert err_resp.json()["error"]["code"] == "service_unavailable"


def test_elasticsearch_outage_trips_circuit_breaker_and_returns_503(
    ctx: TestContext,
) -> None:
    from unittest.mock import AsyncMock

    es_mock = AsyncMock()
    es_mock.indices = AsyncMock()
    es_mock.indices.exists_alias.side_effect = ESConnectionError("ES cluster down")
    failing_es = ElasticsearchSearchManager(client=es_mock)
    ctx.app.dependency_overrides[get_search_backend] = lambda: failing_es

    for _ in range(3):
        resp = ctx.client.get("/api/v1/search?q=station")
        assert resp.status_code == 503
        assert "Retry-After" in resp.headers

    # After 3 failures, circuit breaker is OPEN and short-circuits immediately
    assert failing_es.breaker.state == "open"
    fast_fail = ctx.client.get("/api/v1/search?q=station")
    assert fast_fail.status_code == 503


def test_saved_routes_lifecycle_and_user_isolation(ctx: TestContext) -> None:
    u1 = ctx.client.post(
        "/api/v1/auth/register",
        json={
            "email": "r1@example.com",
            "password": "RouteUser123!",
            "full_name": "Route One",
        },
    ).json()
    u2 = ctx.client.post(
        "/api/v1/auth/register",
        json={
            "email": "r2@example.com",
            "password": "RouteUser123!",
            "full_name": "Route Two",
        },
    ).json()

    h1 = {"Authorization": f"Bearer {u1['access_token']}"}
    h2 = {"Authorization": f"Bearer {u2['access_token']}"}

    saved = ctx.client.post(
        "/api/v1/routing/saved",
        headers=h1,
        json={
            "name": "Morning Commute",
            "route_request": {
                "origin": {"lon": 77.5946, "lat": 12.9716},
                "destination": {"lon": 77.6197, "lat": 12.9738},
                "profile": "cycling",
                "objective": "shortest",
            },
        },
    )
    assert saved.status_code == 201
    route_id = saved.json()["id"]

    # User 1 sees saved route; User 2 sees empty list and cannot delete User 1's route
    assert len(ctx.client.get("/api/v1/routing/saved", headers=h1).json()) == 1
    assert len(ctx.client.get("/api/v1/routing/saved", headers=h2).json()) == 0
    assert ctx.client.delete(f"/api/v1/routing/saved/{route_id}", headers=h2).status_code == 404
    assert ctx.client.delete(f"/api/v1/routing/saved/{route_id}", headers=h1).status_code == 204
    assert len(ctx.client.get("/api/v1/routing/saved", headers=h1).json()) == 0
