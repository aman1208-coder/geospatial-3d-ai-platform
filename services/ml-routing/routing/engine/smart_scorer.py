"""Spatial route-corridor matcher and explicit Smart Routing objective cost scorer."""

import math
from datetime import UTC, datetime

import networkx as nx
from shapely.geometry import LineString

from routing.data.schema import SYNTHETIC_DATA_WARNING
from routing.data.synthetic import DEFAULT_SAMPLE_SEGMENTS, RoadSegmentMetadata
from routing.jobs.scheduler import SegmentForecastRecord
from routing.schemas import (
    CandidateRouteInput,
    ScoredCandidateRoute,
    SmartObjectiveLiteral,
    SmartRouteScoreResponse,
)


class SmartRouteScorer:
    """
    Matches candidate route geometries against monitored road-segment corridors, checks
    staleness & coverage, and evaluates explicit objective costs (`lowest_predicted_eta`
    and `balanced_eta_risk`).
    """

    def __init__(
        self,
        *,
        segments: tuple[RoadSegmentMetadata, ...] = DEFAULT_SAMPLE_SEGMENTS,
        corridor_buffer_meters: float = 250.0,
        min_segment_coverage: float = 0.50,
        staleness_ttl_seconds: int = 900,
        default_risk_weight: float = 0.35,
    ) -> None:
        self.segments = {s.segment_id: s for s in segments}
        self._seg_lines: dict[str, LineString] = {
            s.segment_id: LineString(s.coordinates) for s in segments
        }
        self.corridor_buffer_meters = corridor_buffer_meters
        self.min_segment_coverage = min_segment_coverage
        self.staleness_ttl_seconds = staleness_ttl_seconds
        self.default_risk_weight = default_risk_weight
        self.corridor_graph = self._build_topology_graph(segments)

    @staticmethod
    def _build_topology_graph(segments: tuple[RoadSegmentMetadata, ...]) -> nx.DiGraph:
        g = nx.DiGraph()
        for seg in segments:
            start_node = f"{seg.coordinates[0][0]:.4f},{seg.coordinates[0][1]:.4f}"
            end_node = f"{seg.coordinates[-1][0]:.4f},{seg.coordinates[-1][1]:.4f}"
            g.add_edge(
                start_node,
                end_node,
                segment_id=seg.segment_id,
                length_meters=seg.length_meters,
                free_flow_speed_kph=seg.free_flow_speed_kph,
            )
        return g

    def _meters_to_deg_buffer(self, mean_lat_deg: float) -> float:
        cos_lat = max(0.2, math.cos(math.radians(mean_lat_deg)))
        meters_per_deg = 111_139.0 * cos_lat
        return self.corridor_buffer_meters / meters_per_deg

    def match_candidate_segments(
        self,
        candidate: CandidateRouteInput,
        available_forecasts: dict[str, SegmentForecastRecord],
    ) -> tuple[list[str], float]:
        """Return `(matched_segment_ids, coverage_ratio)` for a candidate route."""
        if candidate.segment_ids is not None:
            requested = [sid for sid in candidate.segment_ids if sid]
            if not requested:
                return [], 0.0
            matched = [sid for sid in requested if sid in available_forecasts]
            coverage = len(matched) / float(len(requested))
            return matched, round(min(1.0, max(0.0, coverage)), 4)

        coords = [(float(pt[0]), float(pt[1])) for pt in candidate.geometry.coordinates]
        route_line = LineString(coords)
        if route_line.length <= 1e-9:
            return [], 0.0

        mean_lat = sum(c[1] for c in coords) / float(len(coords))
        buf_deg = self._meters_to_deg_buffer(mean_lat)
        corridor_poly = route_line.buffer(buf_deg)

        matched_ids: list[str] = []
        covered_length_m = 0.0

        for seg_id, seg_line in self._seg_lines.items():
            if seg_id not in available_forecasts:
                continue
            inter = corridor_poly.intersection(seg_line)
            if not inter.is_empty and (inter.length / max(seg_line.length, 1e-9)) >= 0.25:
                matched_ids.append(seg_id)
                overlap_frac = min(1.0, inter.length / max(seg_line.length, 1e-9))
                covered_length_m += available_forecasts[seg_id].length_meters * overlap_frac

        denom = max(candidate.distance_meters, 1.0)
        coverage = min(1.0, covered_length_m / denom)
        return matched_ids, round(coverage, 4)

    def score_candidates(
        self,
        *,
        objective: SmartObjectiveLiteral,
        candidates: list[CandidateRouteInput],
        forecasts: dict[str, SegmentForecastRecord],
        champion_version: str | None,
        is_synthetic_data: bool,
        horizon_minutes: int = 15,
        risk_weight: float | None = None,
        now_utc: datetime | None = None,
    ) -> SmartRouteScoreResponse:
        ref_now = now_utc or datetime.now(UTC)
        alpha = self.default_risk_weight if risk_weight is None else float(risk_weight)

        if not champion_version:
            return SmartRouteScoreResponse(
                objective=objective,
                risk_weight_applied=alpha,
                fallback_recommended=True,
                fallback_reason="no_promoted_model",
            )

        if not forecasts:
            return SmartRouteScoreResponse(
                objective=objective,
                risk_weight_applied=alpha,
                fallback_recommended=True,
                fallback_reason="no_predictions_available",
                bundle_version=champion_version,
                is_synthetic_data=is_synthetic_data,
                horizon_minutes=horizon_minutes,
            )

        scored: list[ScoredCandidateRoute] = []
        any_stale = False
        max_age = 0.0

        for cand in candidates:
            matched_ids, coverage = self.match_candidate_segments(cand, forecasts)
            if not matched_ids:
                scored.append(
                    ScoredCandidateRoute(
                        candidate_id=cand.candidate_id,
                        base_duration_seconds=round(cand.base_duration_seconds, 2),
                        predicted_duration_seconds=round(cand.base_duration_seconds, 2),
                        weighted_objective_cost=round(cand.base_duration_seconds, 2),
                        mean_eta_multiplier=1.0,
                        mean_hazard_risk=0.0,
                        matched_segments=[],
                        coverage_ratio=0.0,
                    )
                )
                continue

            total_w = 0.0
            weighted_mult = 0.0
            weighted_risk = 0.0
            for sid in matched_ids:
                rec = forecasts[sid]
                age = rec.age_seconds(ref_now)
                max_age = max(max_age, age)
                if rec.is_stale(self.staleness_ttl_seconds, ref_now):
                    any_stale = True
                w = max(rec.length_meters, 10.0)
                total_w += w
                weighted_mult += w * rec.predicted_eta_multiplier
                weighted_risk += w * rec.predicted_hazard_risk

            mean_mult = weighted_mult / total_w
            mean_risk = weighted_risk / total_w

            # Apply predicted multiplier strictly across covered corridor fraction
            effective_mult = coverage * mean_mult + (1.0 - coverage) * 1.0
            pred_dur = cand.base_duration_seconds * effective_mult

            if objective == "lowest_predicted_eta":
                obj_cost = pred_dur
            else:
                obj_cost = pred_dur * (1.0 + alpha * (coverage * mean_risk))

            scored.append(
                ScoredCandidateRoute(
                    candidate_id=cand.candidate_id,
                    base_duration_seconds=round(cand.base_duration_seconds, 2),
                    predicted_duration_seconds=round(pred_dur, 2),
                    weighted_objective_cost=round(obj_cost, 2),
                    mean_eta_multiplier=round(mean_mult, 4),
                    mean_hazard_risk=round(mean_risk, 4),
                    matched_segments=matched_ids,
                    coverage_ratio=coverage,
                )
            )

        if any_stale:
            return SmartRouteScoreResponse(
                objective=objective,
                risk_weight_applied=alpha,
                fallback_recommended=True,
                fallback_reason="stale_predictions",
                bundle_version=champion_version,
                is_synthetic_data=is_synthetic_data,
                horizon_minutes=horizon_minutes,
                max_prediction_age_seconds=round(max_age, 2),
                scored_candidates=scored,
            )

        best_coverage = max((s.coverage_ratio for s in scored), default=0.0)
        if best_coverage < self.min_segment_coverage:
            return SmartRouteScoreResponse(
                objective=objective,
                risk_weight_applied=alpha,
                fallback_recommended=True,
                fallback_reason="insufficient_segment_coverage",
                bundle_version=champion_version,
                is_synthetic_data=is_synthetic_data,
                horizon_minutes=horizon_minutes,
                max_prediction_age_seconds=round(max_age, 2),
                scored_candidates=scored,
            )

        eligible = [s for s in scored if s.coverage_ratio >= self.min_segment_coverage]
        winner = min(
            eligible,
            key=lambda s: (s.weighted_objective_cost, s.predicted_duration_seconds, s.candidate_id),
        )
        return SmartRouteScoreResponse(
            objective=objective,
            risk_weight_applied=alpha,
            fallback_recommended=False,
            fallback_reason=None,
            selected_candidate_id=winner.candidate_id,
            bundle_version=champion_version,
            is_synthetic_data=is_synthetic_data,
            horizon_minutes=horizon_minutes,
            max_prediction_age_seconds=round(max_age, 2),
            scored_candidates=scored,
            warning=SYNTHETIC_DATA_WARNING if is_synthetic_data else None,
        )
