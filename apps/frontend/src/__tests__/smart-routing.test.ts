import { describe, expect, it } from "vitest";
import {
  clampRiskWeight,
  describeSmartRouteStatus,
  formatObjectiveLabel,
  isSmartObjective,
} from "@/lib/smart-routing-utils";
import type { RouteComputeResponse } from "@/types/api";

const baseRoute: RouteComputeResponse = {
  profile: "driving",
  objective: "fastest",
  origin: { lon: 77.5946, lat: 12.9716 },
  destination: { lon: 77.6112, lat: 12.9744 },
  waypoints: [],
  geometry: {
    type: "LineString",
    coordinates: [
      [77.5946, 12.9716],
      [77.6112, 12.9744],
    ],
  },
  distance_meters: 1950,
  duration_seconds: 180,
  steps: [],
  provider: "osrm",
  is_mock: false,
  warning: null,
  cached: false,
};

describe("Phase 4 Smart Routing frontend helpers", () => {
  it("identifies and labels smart predictive objectives", () => {
    expect(isSmartObjective("fastest")).toBe(false);
    expect(isSmartObjective("lowest_predicted_eta")).toBe(true);
    expect(isSmartObjective("balanced_eta_risk")).toBe(true);
    expect(formatObjectiveLabel("lowest_predicted_eta")).toContain("+15m");
  });

  it("clamps risk weight safely to [0, 5]", () => {
    expect(clampRiskWeight(0.35)).toBe(0.35);
    expect(clampRiskWeight(-2)).toBe(0);
    expect(clampRiskWeight(9.5)).toBe(5);
    expect(clampRiskWeight(Number.NaN)).toBe(0.35);
  });

  it("distinguishes predictive trace vs deterministic fallback vs baseline", () => {
    expect(describeSmartRouteStatus(baseRoute).mode).toBe("baseline");

    const fb = describeSmartRouteStatus({
      ...baseRoute,
      objective: "lowest_predicted_eta",
      fallback_used: true,
      fallback_reason: "stale_predictions",
    });
    expect(fb.mode).toBe("fallback");
    expect(fb.summary).toContain("stale_predictions");

    const pred = describeSmartRouteStatus({
      ...baseRoute,
      objective: "balanced_eta_risk",
      prediction_trace: {
        bundle_version: "v-20261207-abc123",
        is_synthetic_data: true,
        horizon_minutes: 15,
        risk_weight_applied: 0.35,
        mean_eta_multiplier: 1.42,
        mean_hazard_risk: 0.28,
        coverage_ratio: 0.85,
        matched_segments: ["seg-mg-road-eb"],
        max_prediction_age_seconds: 42,
      },
    });
    expect(pred.mode).toBe("predictive");
    expect(pred.summary).toContain("1.42x ETA");
    expect(pred.summary).toContain("85%");
  });
});
