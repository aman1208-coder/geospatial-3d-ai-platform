"""Deterministic, clearly labeled synthetic road-segment telemetry & corridor catalog."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from routing.data.schema import ValidatedDataset, validate_telemetry_dataframe


@dataclass(frozen=True)
class RoadSegmentMetadata:
    segment_id: str
    name: str
    road_class: str
    lanes: int
    free_flow_speed_kph: float
    length_meters: float
    # GeoJSON [lon, lat] polyline coordinates for spatial route-corridor matching
    coordinates: tuple[tuple[float, float], ...]


# Sample urban road-network corridors (Bengaluru coordinates matching Phase 1 UI defaults)
DEFAULT_SAMPLE_SEGMENTS: tuple[RoadSegmentMetadata, ...] = (
    RoadSegmentMetadata(
        segment_id="seg-mg-road-eb",
        name="MG Road Arterial Eastbound",
        road_class="arterial",
        lanes=3,
        free_flow_speed_kph=55.0,
        length_meters=1850.0,
        coordinates=((77.5946, 12.9756), (77.6035, 12.9751), (77.6112, 12.9744)),
    ),
    RoadSegmentMetadata(
        segment_id="seg-cubbon-collector-nb",
        name="Cubbon Corridor Collector",
        road_class="collector",
        lanes=2,
        free_flow_speed_kph=45.0,
        length_meters=1420.0,
        coordinates=((77.5900, 12.9716), (77.5946, 12.9756), (77.5992, 12.9810)),
    ),
    RoadSegmentMetadata(
        segment_id="seg-orr-motorway-sb",
        name="Outer Ring Motorway Southbound",
        road_class="motorway",
        lanes=4,
        free_flow_speed_kph=80.0,
        length_meters=3400.0,
        coordinates=((77.6112, 12.9744), (77.6240, 12.9680), (77.6385, 12.9610)),
    ),
    RoadSegmentMetadata(
        segment_id="seg-indiranagar-local-eb",
        name="Indiranagar 100ft Alternate",
        road_class="arterial",
        lanes=2,
        free_flow_speed_kph=50.0,
        length_meters=2200.0,
        coordinates=((77.6112, 12.9744), (77.6280, 12.9785), (77.6408, 12.9719)),
    ),
    RoadSegmentMetadata(
        segment_id="seg-residency-bypass-eb",
        name="Residency Southern Bypass",
        road_class="collector",
        lanes=2,
        free_flow_speed_kph=48.0,
        length_meters=2050.0,
        coordinates=((77.5946, 12.9716), (77.6060, 12.9675), (77.6180, 12.9690)),
    ),
)


def generate_synthetic_telemetry(
    *,
    days: int = 8,
    bucket_minutes: int = 5,
    seed: int = 42,
    segments: tuple[RoadSegmentMetadata, ...] = DEFAULT_SAMPLE_SEGMENTS,
    start_time_utc: datetime | None = None,
) -> ValidatedDataset:
    """
    Generate deterministic synthetic 5-minute road-segment telemetry (`is_synthetic=True`).

    Includes realistic causal dynamics so sequential LSTM and tabular XGBoost models can be
    verified against a naive persistence baseline without fabricating real-world claims:
      - Morning (08:00-10:30) and evening (17:00-20:00) wave buildup & recovery
      - Autoregressive momentum + known shock decay from observable volume/occupancy/CV hazards
      - Non-personal aggregated Phase 3 CV indicators (vehicle count, obstacle & water ratios)
    """
    if days < 2:
        raise ValueError(
            "Synthetic generator requires at least 2 days for train/val/test splitting."
        )

    rng = np.random.default_rng(seed)
    anchor = start_time_utc or datetime(2026, 11, 1, 0, 0, tzinfo=UTC)
    anchor = anchor.replace(
        second=0, microsecond=0, minute=(anchor.minute // bucket_minutes) * bucket_minutes
    )

    steps_per_day = (24 * 60) // bucket_minutes
    total_steps = days * steps_per_day
    timestamps = [anchor + timedelta(minutes=bucket_minutes * i) for i in range(total_steps)]

    records: list[dict[str, object]] = []
    horizon_steps = max(1, 15 // bucket_minutes)

    for seg_idx, seg in enumerate(segments):
        ff = seg.free_flow_speed_kph
        phase_shift = seg_idx * 0.35

        hours = np.array([ts.hour + ts.minute / 60.0 for ts in timestamps], dtype=np.float64)
        dows = np.array([ts.weekday() for ts in timestamps], dtype=np.int32)
        weekend_factor = np.where(dows >= 5, 0.55, 1.0)

        # Smooth bimodal rush-hour demand curve
        morning_peak = np.exp(-0.5 * ((hours - (8.75 + 0.15 * seg_idx)) / 1.15) ** 2)
        evening_peak = 1.15 * np.exp(-0.5 * ((hours - (18.25 + 0.1 * seg_idx)) / 1.35) ** 2)
        demand_wave = np.clip((morning_peak + evening_peak) * weekend_factor, 0.0, 1.4)

        # Precursor build-up wave (volume & CV counts rise ~15m before speed drops)
        lead_demand = np.roll(demand_wave, -horizon_steps)
        lead_demand[-horizon_steps:] = demand_wave[-horizon_steps:]

        volume = seg.lanes * (
            35.0 + 145.0 * lead_demand + 12.0 * np.sin(hours * np.pi / 6.0 + phase_shift)
        ) + rng.normal(0.0, 5.0, size=total_steps)
        volume = np.clip(volume, 4.0, 1800.0)

        # Episodic surface/obstacle hazards detected by fixed CV cameras before slowdown
        cv_obstacle = np.zeros(total_steps, dtype=np.float64)
        cv_water = np.zeros(total_steps, dtype=np.float64)
        for event_start in range(30 + seg_idx * 17, total_steps - 18, 95):
            cv_obstacle[event_start : event_start + 10] = rng.uniform(0.18, 0.45)
        for rain_start in range(70 + seg_idx * 11, total_steps - 24, 140):
            cv_water[rain_start : rain_start + 14] = rng.uniform(0.15, 0.40)

        # Delayed hazard impact on road speed (peaks ~15m after camera/volume precursor)
        delayed_obstacle = np.roll(cv_obstacle, horizon_steps)
        delayed_obstacle[:horizon_steps] = 0.0
        delayed_water = np.roll(cv_water, horizon_steps)
        delayed_water[:horizon_steps] = 0.0

        occupancy = np.clip(
            8.0
            + 62.0 * lead_demand
            + 38.0 * cv_obstacle
            + 22.0 * cv_water
            + rng.normal(0.0, 2.0, size=total_steps),
            2.0,
            96.0,
        )

        # Speed evolves smoothly from demand wave + delayed precursor congestion & CV hazards
        congestion_drop = (
            0.46 * demand_wave
            + 0.34 * delayed_obstacle
            + 0.26 * delayed_water
            + 0.08 * (np.roll(occupancy, horizon_steps) / 100.0)
        )
        congestion_drop[:horizon_steps] = 0.46 * demand_wave[:horizon_steps]
        raw_speed = ff * (1.0 - np.clip(congestion_drop, 0.0, 0.78)) + rng.normal(
            0.0, 1.1, size=total_steps
        )
        speed = np.clip(raw_speed, max(6.0, ff * 0.16), ff * 1.06)

        cv_veh = np.clip(
            (volume / (seg.lanes * 9.5))
            + 14.0 * cv_obstacle
            + rng.normal(0.0, 0.8, size=total_steps),
            0.0,
            120.0,
        )
        cv_vis = np.clip(
            0.95 - 0.55 * cv_water - 0.15 * cv_obstacle + rng.normal(0.0, 0.02, size=total_steps),
            0.20,
            1.0,
        )

        for i, ts in enumerate(timestamps):
            records.append(
                {
                    "segment_id": seg.segment_id,
                    "timestamp_utc": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "speed_kph": round(float(speed[i]), 3),
                    "free_flow_speed_kph": float(ff),
                    "length_meters": float(seg.length_meters),
                    "volume_veh_per_5m": round(float(volume[i]), 2),
                    "occupancy_pct": round(float(occupancy[i]), 2),
                    "road_class": seg.road_class,
                    "lanes": int(seg.lanes),
                    "cv_vehicle_count": round(float(cv_veh[i]), 2),
                    "cv_obstacle_area_ratio": round(float(cv_obstacle[i]), 4),
                    "cv_water_area_ratio": round(float(cv_water[i]), 4),
                    "cv_visibility_score": round(float(cv_vis[i]), 4),
                }
            )

    df = pd.DataFrame.from_records(records)
    return validate_telemetry_dataframe(df, is_synthetic=True, bucket_minutes=bucket_minutes)
