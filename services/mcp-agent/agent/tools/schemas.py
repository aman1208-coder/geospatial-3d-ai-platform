"""Strict Pydantic v2 argument schemas for every allow-listed tool."""

import math
import uuid
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


def _finite(*values: float) -> None:
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Coordinates must be finite numbers.")


class SearchLocationsArgs(StrictArgs):
    q: str | None = Field(default=None, max_length=200)
    category: str | None = Field(default=None, max_length=80)
    near_lon: float | None = Field(default=None, ge=-180, le=180)
    near_lat: float | None = Field(default=None, ge=-90, le=90)
    radius_meters: float | None = Field(default=None, gt=0, le=500_000)
    limit: int = Field(default=10, ge=1, le=25)

    @model_validator(mode="after")
    def _pair(self) -> "SearchLocationsArgs":
        if (self.near_lon is None) != (self.near_lat is None):
            raise ValueError("near_lon and near_lat must be provided together.")
        if self.near_lon is not None and self.near_lat is not None:
            _finite(self.near_lon, self.near_lat)
        return self


class ComputeSmartRouteArgs(StrictArgs):
    origin_lon: float = Field(ge=-180, le=180)
    origin_lat: float = Field(ge=-90, le=90)
    destination_lon: float = Field(ge=-180, le=180)
    destination_lat: float = Field(ge=-90, le=90)
    profile: Literal["driving", "walking", "cycling"] = "driving"
    objective: Literal["lowest_predicted_eta", "balanced_eta_risk"] = "lowest_predicted_eta"
    risk_weight: float | None = Field(default=None, ge=0, le=5)

    @model_validator(mode="after")
    def _finite_coords(self) -> "ComputeSmartRouteArgs":
        _finite(self.origin_lon, self.origin_lat, self.destination_lon, self.destination_lat)
        return self


class Get3dgsJobStatusArgs(StrictArgs):
    job_id: uuid.UUID


class ListVisionModelsArgs(StrictArgs):
    pass


class QueryPlatformDocsArgs(StrictArgs):
    query: str = Field(min_length=2, max_length=500)
    top_k: int = Field(default=4, ge=1, le=8)


class CreateGeoFeatureArgs(StrictArgs):
    name: str = Field(min_length=1, max_length=200)
    category: str = Field(min_length=1, max_length=80)
    description: str | None = Field(default=None, max_length=2000)
    visibility: Literal["public", "private"] = "private"
    longitude: float = Field(ge=-180, le=180)
    latitude: float = Field(ge=-90, le=90)

    @field_validator("name", "category")
    @classmethod
    def _non_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Field cannot be blank.")
        return v

    @model_validator(mode="after")
    def _finite_coords(self) -> "CreateGeoFeatureArgs":
        _finite(self.longitude, self.latitude)
        return self


class Submit3dgsJobArgs(StrictArgs):
    name: str = Field(min_length=1, max_length=200)
    visibility: Literal["public", "private"] = "private"
    feature_id: uuid.UUID | None = None
