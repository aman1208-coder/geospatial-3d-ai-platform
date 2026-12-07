"""Strict WGS84 (EPSG:4326) coordinate and GeoJSON geometry schemas."""

import math
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, model_validator
from shapely.geometry import mapping, shape
from shapely.validation import explain_validity


def validate_lon_lat_pair(coord: list[float] | tuple[float, float]) -> list[float]:
    if len(coord) < 2 or len(coord) > 3:
        raise ValueError("Coordinate must contain [longitude, latitude] (optional elevation).")
    lon, lat = float(coord[0]), float(coord[1])
    if not (math.isfinite(lon) and math.isfinite(lat)):
        raise ValueError("Longitude and latitude must be finite numbers.")
    if not (-180.0 <= lon <= 180.0):
        raise ValueError(f"Longitude {lon} is out of bounds [-180.0, 180.0].")
    if not (-90.0 <= lat <= 90.0):
        raise ValueError(f"Latitude {lat} is out of bounds [-90.0, 90.0].")
    if len(coord) == 3:
        elev = float(coord[2])
        if not math.isfinite(elev):
            raise ValueError("Elevation must be a finite number.")
        return [lon, lat, elev]
    return [lon, lat]


class CoordinatePoint(BaseModel):
    """Explicit named lon/lat coordinate pair for query and routing inputs."""

    lon: float = Field(..., ge=-180.0, le=180.0, description="WGS84 longitude [-180, 180]")
    lat: float = Field(..., ge=-90.0, le=90.0, description="WGS84 latitude [-90, 90]")

    @model_validator(mode="after")
    def check_finite(self) -> "CoordinatePoint":
        if not (math.isfinite(self.lon) and math.isfinite(self.lat)):
            raise ValueError("Longitude and latitude must be finite numbers.")
        return self


class BoundingBox(BaseModel):
    min_lon: float = Field(..., ge=-180.0, le=180.0)
    min_lat: float = Field(..., ge=-90.0, le=90.0)
    max_lon: float = Field(..., ge=-180.0, le=180.0)
    max_lat: float = Field(..., ge=-90.0, le=90.0)

    @model_validator(mode="after")
    def validate_bounds_order(self) -> "BoundingBox":
        if not all(
            math.isfinite(v) for v in (self.min_lon, self.min_lat, self.max_lon, self.max_lat)
        ):
            raise ValueError("Bounding box coordinates must be finite numbers.")
        if self.min_lon >= self.max_lon:
            raise ValueError("min_lon must be strictly less than max_lon.")
        if self.min_lat >= self.max_lat:
            raise ValueError("min_lat must be strictly less than max_lat.")
        return self


class GeoJSONPoint(BaseModel):
    type: Literal["Point"] = "Point"
    coordinates: list[float]

    @model_validator(mode="after")
    def check_point(self) -> "GeoJSONPoint":
        self.coordinates = validate_lon_lat_pair(self.coordinates)
        return self


class GeoJSONLineString(BaseModel):
    type: Literal["LineString"] = "LineString"
    coordinates: list[list[float]] = Field(..., min_length=2)

    @model_validator(mode="after")
    def check_linestring(self) -> "GeoJSONLineString":
        self.coordinates = [validate_lon_lat_pair(c) for c in self.coordinates]
        geom = shape({"type": "LineString", "coordinates": self.coordinates})
        if not geom.is_valid or geom.length == 0.0:
            raise ValueError("LineString must contain at least two distinct valid coordinates.")
        return self


class GeoJSONPolygon(BaseModel):
    type: Literal["Polygon"] = "Polygon"
    coordinates: list[list[list[float]]] = Field(..., min_length=1)

    @model_validator(mode="after")
    def check_polygon(self) -> "GeoJSONPolygon":
        normalized_rings: list[list[list[float]]] = []
        for ring_idx, ring in enumerate(self.coordinates):
            if len(ring) < 4:
                raise ValueError(f"Polygon ring {ring_idx} must have at least 4 coordinate pairs.")
            norm_ring = [validate_lon_lat_pair(c) for c in ring]
            if norm_ring[0][:2] != norm_ring[-1][:2]:
                raise ValueError(
                    f"Polygon ring {ring_idx} must be closed (first and last positions equal)."
                )
            normalized_rings.append(norm_ring)

        self.coordinates = normalized_rings
        geom = shape({"type": "Polygon", "coordinates": self.coordinates})
        if not geom.is_valid or geom.area == 0.0:
            reason = explain_validity(geom)
            raise ValueError(f"Invalid Polygon geometry: {reason}")
        return self


GeoJSONGeometry = Annotated[
    GeoJSONPoint | GeoJSONLineString | GeoJSONPolygon,
    Field(discriminator="type"),
]


def geometry_to_geojson_dict(geom_obj: GeoJSONGeometry) -> dict[str, Any]:
    return geom_obj.model_dump()


def shapely_to_geojson_dict(shapely_geom: Any) -> dict[str, Any]:
    raw = dict(mapping(shapely_geom))

    # Convert nested coordinate tuples to JSON-friendly lists
    def _tups_to_lists(obj: Any) -> Any:
        if isinstance(obj, tuple | list):
            return [_tups_to_lists(item) for item in obj]
        return obj

    raw["coordinates"] = _tups_to_lists(raw["coordinates"])
    return raw
