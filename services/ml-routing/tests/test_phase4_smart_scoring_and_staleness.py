"""Tests for SmartRouteScorer objective selection, missing coverage, and stale fallback."""

from datetime import UTC, datetime, timedelta

from routing.engine.smart_scorer import SmartRouteScorer
from routing.jobs.scheduler import SegmentForecastRecord
from routing.schemas import CandidateLineGeometry, CandidateRouteInput


def _make_forecast(
    segment_id: str,
    *,
    eta_mult: float,
    hazard: float,
    age_seconds: int = 30,
    now_utc: datetime,
) -> SegmentForecastRecord:
    obs = now_utc - timedelta(seconds=age_seconds)
    exp = obs + timedelta(seconds=900)
    tgt = obs + timedelta(minutes=15)
    return SegmentForecastRecord(
        prediction_id=f"p-{segment_id}",
        segment_id=segment_id,
        predicted_speed_kph=32.0,
        predicted_eta_multiplier=eta_mult,
        predicted_hazard_risk=hazard,
        free_flow_speed_kph=50.0,
        length_meters=2000.0,
        observed_at_utc=obs.strftime("%Y-%m-%dT%H:%M:%SZ"),
        predicted_for_utc=tgt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        expires_at_utc=exp.strftime("%Y-%m-%dT%H:%M:%SZ"),
        bundle_version="v-champ-1",
        is_synthetic_data=True,
    )


def test_smart_scorer_selects_objective_winner_and_flags_stale_or_missing() -> None:
    scorer = SmartRouteScorer(staleness_ttl_seconds=900, min_segment_coverage=0.50)
    now_utc = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)

    # Candidate A: shorter base duration (200s) along MG Road, slightly faster predicted ETA (250s),
    # BUT severe flood/obstacle hazard risk (0.85)
    cand_a = CandidateRouteInput(
        candidate_id="cand-arterial-fast-risky",
        geometry=CandidateLineGeometry(
            coordinates=[[77.5946, 12.9756], [77.6035, 12.9751], [77.6112, 12.9744]]
        ),
        distance_meters=1850.0,
        base_duration_seconds=200.0,
        segment_ids=["seg-mg-road-eb"],
    )
    # Candidate B: longer base duration (220s) along Residency Bypass, predicted ETA (264s),
    # with minimal hazard risk (0.05)
    cand_b = CandidateRouteInput(
        candidate_id="cand-bypass-safe",
        geometry=CandidateLineGeometry(
            coordinates=[[77.5946, 12.9716], [77.6060, 12.9675], [77.6180, 12.9690]]
        ),
        distance_meters=2050.0,
        base_duration_seconds=220.0,
        segment_ids=["seg-residency-bypass-eb"],
    )

    fresh_forecasts = {
        "seg-mg-road-eb": _make_forecast(
            "seg-mg-road-eb", eta_mult=1.25, hazard=0.85, age_seconds=45, now_utc=now_utc
        ),
        "seg-residency-bypass-eb": _make_forecast(
            "seg-residency-bypass-eb", eta_mult=1.20, hazard=0.05, age_seconds=45, now_utc=now_utc
        ),
    }

    # 1. Under lowest_predicted_eta: cand_a (200 * 1.25 = 250s) beats cand_b (220 * 1.20 = 264s)
    eta_res = scorer.score_candidates(
        objective="lowest_predicted_eta",
        candidates=[cand_a, cand_b],
        forecasts=fresh_forecasts,
        champion_version="v-champ-1",
        is_synthetic_data=True,
        now_utc=now_utc,
    )
    assert eta_res.fallback_recommended is False
    assert eta_res.selected_candidate_id == "cand-arterial-fast-risky"

    # 2. Under balanced_eta_risk (alpha=0.5):
    #    cand_a cost = 250 * (1 + 0.5 * 0.85) = 356.25
    #    cand_b cost = 264 * (1 + 0.5 * 0.05) = 270.60 -> cand_b wins!
    bal_res = scorer.score_candidates(
        objective="balanced_eta_risk",
        candidates=[cand_a, cand_b],
        forecasts=fresh_forecasts,
        champion_version="v-champ-1",
        is_synthetic_data=True,
        risk_weight=0.50,
        now_utc=now_utc,
    )
    assert bal_res.fallback_recommended is False
    assert bal_res.selected_candidate_id == "cand-bypass-safe"

    # 3. Stale predictions (>900s old) trigger deterministic fallback recommendation
    stale_forecasts = {
        "seg-mg-road-eb": _make_forecast(
            "seg-mg-road-eb", eta_mult=1.25, hazard=0.2, age_seconds=1200, now_utc=now_utc
        ),
    }
    stale_res = scorer.score_candidates(
        objective="lowest_predicted_eta",
        candidates=[cand_a],
        forecasts=stale_forecasts,
        champion_version="v-champ-1",
        is_synthetic_data=True,
        now_utc=now_utc,
    )
    assert stale_res.fallback_recommended is True
    assert stale_res.fallback_reason == "stale_predictions"

    # 4. Missing segment coverage triggers deterministic fallback recommendation
    uncovered = CandidateRouteInput(
        candidate_id="cand-remote",
        geometry=CandidateLineGeometry(coordinates=[[10.0, 10.0], [10.1, 10.1]]),
        distance_meters=5000.0,
        base_duration_seconds=400.0,
    )
    miss_res = scorer.score_candidates(
        objective="lowest_predicted_eta",
        candidates=[uncovered],
        forecasts=fresh_forecasts,
        champion_version="v-champ-1",
        is_synthetic_data=True,
        now_utc=now_utc,
    )
    assert miss_res.fallback_recommended is True
    assert miss_res.fallback_reason == "insufficient_segment_coverage"
