"""Explicitly marked geodesic mock routing adapter for local development ONLY.

Used ONLY when OSRM road-network container/extract is unavailable in local dev/test
and ROUTING_ALLOW_DEV_MOCK=true. Never claims real road-network routing.
"""

import math

from app.core.exceptions import ValidationAppError
from app.schemas.common import CoordinatePoint, GeoJSONLineString
from app.schemas.routing import RouteComputeRequest, RouteComputeResponse, RouteStep

EARTH_RADIUS_METERS = 6_371_008.8

PROFILE_SPEED_MPS: dict[str, float] = {
    "driving": 11.11,  # ~40 km/h urban baseline
    "cycling": 4.17,  # ~15 km/h
    "walking": 1.39,  # ~5 km/h
}

MOCK_WARNING_MESSAGE = (
    "LOCAL DEV MOCK ADAPTER: Straight-line geodesic approximation returned because "
    "the OSRM road-network service or OSM extract is unavailable. Not real street routing."
)


def haversine_meters(a: CoordinatePoint, b: CoordinatePoint) -> float:
    lat1, lon1 = math.radians(a.lat), math.radians(a.lon)
    lat2, lon2 = math.radians(b.lat), math.radians(b.lon)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    hav = math.sin(dlat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_METERS * math.asin(min(1.0, math.sqrt(hav)))


class DevMockRoutingAdapter:
    provider_name = "dev-mock-geodesic"

    async def compute_route(self, req: RouteComputeRequest) -> RouteComputeResponse:
        ordered_points = [req.origin, *req.waypoints, req.destination]
        total_distance = 0.0
        steps: list[RouteStep] = []
        coords: list[list[float]] = [[req.origin.lon, req.origin.lat]]

        speed = PROFILE_SPEED_MPS[req.profile]
        # Shortest objective uses direct chords; fastest adds slight urban detour factor
        detour_factor = 1.0 if req.objective == "shortest" else 1.12

        for idx in range(len(ordered_points) - 1):
            p1 = ordered_points[idx]
            p2 = ordered_points[idx + 1]
            leg_dist = haversine_meters(p1, p2) * detour_factor
            leg_dur = leg_dist / speed
            total_distance += leg_dist
            coords.append([p2.lon, p2.lat])
            steps.append(
                RouteStep(
                    instruction=(
                        f"[DEV MOCK] Proceed {round(leg_dist)}m toward "
                        f"({p2.lat:.5f}, {p2.lon:.5f})"
                    ),
                    distance_meters=round(leg_dist, 2),
                    duration_seconds=round(leg_dur, 2),
                )
            )

        if total_distance < 1.0:
            raise ValidationAppError(
                "Origin and destination must be distinct locations at least 1 meter apart."
            )

        total_duration = total_distance / speed
        return RouteComputeResponse(
            profile=req.profile,
            objective=req.objective,
            origin=req.origin,
            destination=req.destination,
            waypoints=req.waypoints,
            geometry=GeoJSONLineString(type="LineString", coordinates=coords),
            distance_meters=round(total_distance, 2),
            duration_seconds=round(total_duration, 2),
            steps=steps,
            provider=self.provider_name,
            is_mock=True,
            warning=MOCK_WARNING_MESSAGE,
            cached=False,
        )

    async def compute_candidate_routes(
        self,
        req: RouteComputeRequest,
    ) -> list[RouteComputeResponse]:
        primary = await self.compute_route(req)
        mid_lon = (req.origin.lon + req.destination.lon) / 2.0 + 0.0045
        mid_lat = (req.origin.lat + req.destination.lat) / 2.0 - 0.0045
        alt_coords = [
            [req.origin.lon, req.origin.lat],
            [round(mid_lon, 6), round(mid_lat, 6)],
            [req.destination.lon, req.destination.lat],
        ]
        alt_dist = round(primary.distance_meters * 1.14, 2)
        alt_dur = round(primary.duration_seconds * 1.14, 2)
        alternate = primary.model_copy(
            update={
                "geometry": GeoJSONLineString(type="LineString", coordinates=alt_coords),
                "distance_meters": alt_dist,
                "duration_seconds": alt_dur,
            }
        )
        return [primary, alternate]
