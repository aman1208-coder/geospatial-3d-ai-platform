"""Self-hosted OSRM HTTP routing engine adapter with circuit-breaker protection."""

from typing import Any

import httpx

from app.clients.routing.mock_adapter import haversine_meters
from app.config import settings
from app.core.circuit_breaker import CircuitBreaker
from app.core.exceptions import UpstreamUnavailableError, ValidationAppError
from app.schemas.common import GeoJSONLineString
from app.schemas.routing import RouteComputeRequest, RouteComputeResponse, RouteStep

OSRM_PROFILE_MAP: dict[str, str] = {
    "driving": "driving",
    "walking": "foot",
    "cycling": "bike",
}

OSRM_TRIP_EXCEPTIONS: tuple[type[BaseException], ...] = (
    OSError,
    TimeoutError,
    httpx.TimeoutException,
    httpx.NetworkError,
)


class OSRMRoutingAdapter:
    provider_name = "osrm"

    def __init__(
        self,
        base_url: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = (base_url or settings.osrm_base_url).rstrip("/")
        self._client = http_client or httpx.AsyncClient(timeout=settings.osrm_timeout_seconds)
        self._owns_client = http_client is None
        self.breaker = CircuitBreaker(
            service_name="osrm",
            failure_threshold=settings.circuit_breaker_failure_threshold,
            recovery_seconds=settings.circuit_breaker_recovery_seconds,
        )

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _parse_candidate(
        self,
        chosen: dict[str, Any],
        req: RouteComputeRequest,
    ) -> RouteComputeResponse:
        steps: list[RouteStep] = []
        for leg in chosen.get("legs", []):
            for st in leg.get("steps", []):
                maneuver = st.get("maneuver", {})
                m_type = maneuver.get("type", "proceed")
                modifier = maneuver.get("modifier")
                road_name = st.get("name") or "unnamed road"
                action = f"{m_type} {modifier}".strip() if modifier else str(m_type)
                steps.append(
                    RouteStep(
                        instruction=f"{action.capitalize()} onto {road_name}",
                        distance_meters=round(float(st.get("distance", 0.0)), 2),
                        duration_seconds=round(float(st.get("duration", 0.0)), 2),
                    )
                )

        geom_raw = chosen.get("geometry") or {}
        return RouteComputeResponse(
            profile=req.profile,
            objective=req.objective,
            origin=req.origin,
            destination=req.destination,
            waypoints=req.waypoints,
            geometry=GeoJSONLineString.model_validate(geom_raw),
            distance_meters=round(float(chosen.get("distance", 0.0)), 2),
            duration_seconds=round(float(chosen.get("duration", 0.0)), 2),
            steps=steps,
            provider=self.provider_name,
            is_mock=False,
            warning=None,
            cached=False,
        )

    async def compute_candidate_routes(
        self,
        req: RouteComputeRequest,
    ) -> list[RouteComputeResponse]:
        if haversine_meters(req.origin, req.destination) < 1.0 and not req.waypoints:
            raise ValidationAppError(
                "Origin and destination must be distinct locations at least 1 meter apart."
            )

        ordered_pts = [req.origin, *req.waypoints, req.destination]
        coord_path = ";".join(f"{pt.lon},{pt.lat}" for pt in ordered_pts)
        osrm_profile = OSRM_PROFILE_MAP[req.profile]
        url = f"{self._base_url}/route/v1/{osrm_profile}/{coord_path}"
        params = {
            "overview": "full",
            "geometries": "geojson",
            "steps": "true",
            "alternatives": "true",
        }

        async def _call_osrm() -> dict[str, Any]:
            resp = await self._client.get(url, params=params)
            if resp.status_code >= 500:
                raise UpstreamUnavailableError(
                    service_name="osrm",
                    message=f"OSRM routing engine returned HTTP {resp.status_code}.",
                )
            data: dict[str, Any] = resp.json()
            if resp.status_code >= 400 or data.get("code") != "Ok":
                osrm_code = data.get("code", "RoutingError")
                osrm_msg = data.get("message", "Unable to compute route for coordinates.")
                raise ValidationAppError(f"OSRM {osrm_code}: {osrm_msg}")
            return data

        payload = await self.breaker.call(_call_osrm, trip_exceptions=OSRM_TRIP_EXCEPTIONS)
        candidates: list[dict[str, Any]] = payload.get("routes") or []
        if not candidates:
            raise ValidationAppError("OSRM returned no candidate routes for the given waypoints.")

        sort_key = "distance" if req.objective == "shortest" else "duration"
        ordered_raw = sorted(candidates, key=lambda r: float(r.get(sort_key, float("inf"))))
        return [self._parse_candidate(cand, req) for cand in ordered_raw]

    async def compute_route(self, req: RouteComputeRequest) -> RouteComputeResponse:
        parsed = await self.compute_candidate_routes(req)
        return parsed[0]


osrm_routing_adapter = OSRMRoutingAdapter()
