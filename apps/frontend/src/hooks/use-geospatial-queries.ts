import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { apiFetch } from "@/lib/api-client";
import { useAuthStore } from "@/store/auth-store";
import type {
  FeatureCollectionResponse,
  FeatureCreatePayload,
  FeatureItem,
  ReadinessResponse,
  ReindexSummaryResponse,
  RouteComputeRequest,
  RouteComputeResponse,
  SavedRouteItem,
  SearchResponse,
} from "@/types/api";

export function useReadinessQuery() {
  return useQuery({
    queryKey: ["system", "readiness"],
    queryFn: () => apiFetch<ReadinessResponse>("/api/v1/health/ready"),
    refetchInterval: 30_000,
    retry: false,
  });
}

export function useFeaturesQuery(params: {
  bbox: [number, number, number, number] | null;
  category: string;
  visibility: "all" | "public" | "private";
}) {
  const userId = useAuthStore((s) => s.user?.id ?? "anonymous");
  return useQuery({
    // Keyed by userId to strictly isolate private cached responses in React Query
    queryKey: ["features", userId, params.bbox, params.category, params.visibility],
    queryFn: () => {
      const qs = new URLSearchParams();
      if (params.bbox) {
        qs.set("bbox", params.bbox.map((n) => n.toFixed(5)).join(","));
      }
      if (params.category.trim()) {
        qs.set("category", params.category.trim());
      }
      if (params.visibility !== "all" && userId !== "anonymous") {
        qs.set("visibility", params.visibility);
      }
      qs.set("limit", "150");
      return apiFetch<FeatureCollectionResponse>(`/api/v1/features?${qs.toString()}`);
    },
    retry: 1,
  });
}

export function useCreateFeatureMutation() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (payload: FeatureCreatePayload) =>
      apiFetch<FeatureItem>("/api/v1/features", {
        method: "POST",
        body: JSON.stringify(payload),
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["features"] });
      void queryClient.invalidateQueries({ queryKey: ["search"] });
    },
  });
}

export function useDeleteFeatureMutation() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (featureId: string) =>
      apiFetch<void>(`/api/v1/features/${featureId}`, { method: "DELETE" }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["features"] });
      void queryClient.invalidateQueries({ queryKey: ["search"] });
    },
  });
}

export function useSearchQuery(params: {
  q: string;
  category: string;
  useViewportBbox: boolean;
  bbox: [number, number, number, number] | null;
}) {
  const userId = useAuthStore((s) => s.user?.id ?? "anonymous");
  const trimmed = params.q.trim();
  return useQuery({
    queryKey: [
      "search",
      userId,
      trimmed,
      params.category,
      params.useViewportBbox ? params.bbox : null,
    ],
    enabled: trimmed.length >= 2 || params.category.trim().length > 0,
    queryFn: () => {
      const qs = new URLSearchParams();
      if (trimmed) {
        qs.set("q", trimmed);
      }
      if (params.category.trim()) {
        qs.set("category", params.category.trim());
      }
      if (params.useViewportBbox && params.bbox) {
        qs.set("bbox", params.bbox.map((n) => n.toFixed(5)).join(","));
      }
      return apiFetch<SearchResponse>(`/api/v1/search?${qs.toString()}`);
    },
    retry: false,
  });
}

export function useComputeRouteMutation() {
  return useMutation({
    mutationFn: (payload: RouteComputeRequest) =>
      apiFetch<RouteComputeResponse>("/api/v1/routing/compute", {
        method: "POST",
        body: JSON.stringify(payload),
      }),
  });
}

export function useSavedRoutesQuery() {
  const userId = useAuthStore((s) => s.user?.id ?? null);
  return useQuery({
    queryKey: ["saved-routes", userId],
    enabled: Boolean(userId),
    queryFn: () => apiFetch<SavedRouteItem[]>("/api/v1/routing/saved"),
  });
}

export function useSaveRouteMutation() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (payload: { name: string; route_request: RouteComputeRequest }) =>
      apiFetch<SavedRouteItem>("/api/v1/routing/saved", {
        method: "POST",
        body: JSON.stringify(payload),
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["saved-routes"] });
    },
  });
}

export function useDeleteSavedRouteMutation() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (routeId: string) =>
      apiFetch<void>(`/api/v1/routing/saved/${routeId}`, { method: "DELETE" }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["saved-routes"] });
    },
  });
}

export function useAdminReindexMutation() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: () =>
      apiFetch<ReindexSummaryResponse>("/api/v1/admin/search/reindex", {
        method: "POST",
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["search"] });
      void queryClient.invalidateQueries({ queryKey: ["features"] });
    },
  });
}
