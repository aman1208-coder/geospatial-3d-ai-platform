import type { RouteComputeResponse, RouteObjective } from "@/types/api";

export const SMART_OBJECTIVES: readonly RouteObjective[] = [
  "lowest_predicted_eta",
  "balanced_eta_risk",
];

export function isSmartObjective(objective: RouteObjective): boolean {
  return SMART_OBJECTIVES.includes(objective);
}

export function formatObjectiveLabel(objective: RouteObjective): string {
  switch (objective) {
    case "fastest":
      return "Fastest (Baseline)";
    case "shortest":
      return "Shortest Distance";
    case "lowest_predicted_eta":
      return "Smart: Lowest Predicted ETA (+15m)";
    case "balanced_eta_risk":
      return "Smart: Balanced ETA & Hazard Risk";
  }
}

export function clampRiskWeight(raw: number): number {
  if (!Number.isFinite(raw)) {
    return 0.35;
  }
  return Math.min(5.0, Math.max(0.0, Number(raw.toFixed(2))));
}

export function describeSmartRouteStatus(route: RouteComputeResponse): {
  mode: "baseline" | "fallback" | "predictive";
  summary: string;
} {
  if (route.fallback_used) {
    return {
      mode: "fallback",
      summary: `Reverted to Phase 1 baseline (${route.fallback_reason ?? "predictions_unavailable"})`,
    };
  }
  if (route.prediction_trace) {
    const mult = route.prediction_trace.mean_eta_multiplier.toFixed(2);
    const cov = Math.round(route.prediction_trace.coverage_ratio * 100);
    return {
      mode: "predictive",
      summary: `Model ${route.prediction_trace.bundle_version} · ${mult}x ETA (${cov}% corridor coverage)`,
    };
  }
  return {
    mode: "baseline",
    summary: `Baseline ${route.provider} (${route.objective})`,
  };
}
