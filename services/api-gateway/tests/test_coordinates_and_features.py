"""Tests for strict coordinate bounds, GeoJSON validation, and spatial queries."""

from app.core.security import hash_password
from app.db.models.user import UserRole
from tests.conftest import TestContext


async def _editor_headers(ctx: TestContext, email: str = "editor@example.com") -> dict[str, str]:
    await ctx.user_repo.create(
        email=email,
        hashed_password=hash_password("EditorPass123!"),
        full_name="Geo Editor",
        role=UserRole.EDITOR.value,
    )
    tok = ctx.client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": "EditorPass123!"},
    ).json()["access_token"]
    return {"Authorization": f"Bearer {tok}"}


async def test_coordinate_and_geometry_validation_rejects_invalid_inputs(
    ctx: TestContext,
) -> None:
    headers = await _editor_headers(ctx)

    # Latitude > 90
    bad_lat = ctx.client.post(
        "/api/v1/features",
        headers=headers,
        json={
            "name": "Out of bounds lat",
            "category": "sensor",
            "visibility": "public",
            "geometry": {"type": "Point", "coordinates": [77.59, 95.2]},
        },
    )
    assert bad_lat.status_code == 422

    # Longitude < -180
    bad_lon = ctx.client.post(
        "/api/v1/features",
        headers=headers,
        json={
            "name": "Out of bounds lon",
            "category": "sensor",
            "visibility": "public",
            "geometry": {"type": "Point", "coordinates": [-181.0, 12.97]},
        },
    )
    assert bad_lon.status_code == 422

    # Unclosed polygon
    unclosed_poly = ctx.client.post(
        "/api/v1/features",
        headers=headers,
        json={
            "name": "Open Polygon",
            "category": "zone",
            "visibility": "public",
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[77.58, 12.96], [77.60, 12.96], [77.60, 12.98], [77.58, 12.98]]],
            },
        },
    )
    assert unclosed_poly.status_code == 422

    # Self-intersecting bowtie polygon
    bowtie_poly = ctx.client.post(
        "/api/v1/features",
        headers=headers,
        json={
            "name": "Bowtie Polygon",
            "category": "zone",
            "visibility": "public",
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [
                        [77.58, 12.96],
                        [77.60, 12.98],
                        [77.60, 12.96],
                        [77.58, 12.98],
                        [77.58, 12.96],
                    ]
                ],
            },
        },
    )
    assert bowtie_poly.status_code == 422

    # Invalid reversed bbox (min_lon >= max_lon)
    bad_bbox = ctx.client.get("/api/v1/features?bbox=77.65,12.90,77.50,13.05")
    assert bad_bbox.status_code == 422


async def test_spatial_queries_point_line_polygon_bbox_radius_and_intersects(
    ctx: TestContext,
) -> None:
    headers = await _editor_headers(ctx)

    # 1. Point in central Bengaluru
    pt_resp = ctx.client.post(
        "/api/v1/features",
        headers=headers,
        json={
            "name": "Cubbon Sensor Node",
            "category": "sensor",
            "visibility": "public",
            "geometry": {"type": "Point", "coordinates": [77.5929, 12.9763]},
            "properties": {"elevation_m": 920},
        },
    )
    assert pt_resp.status_code == 201

    # 2. LineString corridor nearby
    line_resp = ctx.client.post(
        "/api/v1/features",
        headers=headers,
        json={
            "name": "MG Road Transit Corridor",
            "category": "corridor",
            "visibility": "public",
            "geometry": {
                "type": "LineString",
                "coordinates": [[77.5950, 12.9756], [77.6197, 12.9738]],
            },
        },
    )
    assert line_resp.status_code == 201

    # 3. Distant Point in Mumbai
    distant_resp = ctx.client.post(
        "/api/v1/features",
        headers=headers,
        json={
            "name": "Marine Drive Beacon",
            "category": "sensor",
            "visibility": "public",
            "geometry": {"type": "Point", "coordinates": [72.8232, 18.9438]},
        },
    )
    assert distant_resp.status_code == 201

    # BBox query around Bengaluru returns only the 2 Bengaluru features
    bbox_res = ctx.client.get("/api/v1/features?bbox=77.55,12.95,77.65,13.00")
    assert bbox_res.status_code == 200
    assert bbox_res.json()["total"] == 2

    # Radius query within 3km of Cubbon Park
    rad_res = ctx.client.get(
        "/api/v1/features?near_lon=77.5929&near_lat=12.9763&radius_meters=3000"
    )
    assert rad_res.status_code == 200
    names = {item["name"] for item in rad_res.json()["items"]}
    assert "Cubbon Sensor Node" in names
    assert "Marine Drive Beacon" not in names

    # Polygon intersection query
    inter_res = ctx.client.post(
        "/api/v1/features/intersects",
        json={
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [
                        [77.585, 12.970],
                        [77.600, 12.970],
                        [77.600, 12.980],
                        [77.585, 12.980],
                        [77.585, 12.970],
                    ]
                ],
            }
        },
    )
    assert inter_res.status_code == 200
    assert inter_res.json()["total"] == 2
