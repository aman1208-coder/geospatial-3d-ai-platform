"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import { apiFetch } from "@/lib/api-client";
import { isAdminUser, useAuthStore } from "@/store/auth-store";
import type {
  VisionClusterMetricsResponse,
  VisionDepthResponse,
  VisionDetectionResponse,
  VisionSegmentationResponse,
} from "@/types/api";

const API_BASE = (
  process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000"
).replace(/\/$/, "");

async function postVisionMultipart<T>(
  endpoint: string,
  formData: FormData,
  accessToken: string | null
): Promise<T> {
  const resp = await fetch(`${API_BASE}${endpoint}`, {
    method: "POST",
    headers: accessToken ? { Authorization: `Bearer ${accessToken}` } : {},
    body: formData,
  });
  const body = await resp.json().catch(() => null);
  if (!resp.ok) {
    throw new Error(
      body?.error?.message || `Vision inference failed with HTTP ${resp.status}`
    );
  }
  return body as T;
}

export function useVisionDetectMutation() {
  const accessToken = useAuthStore((s) => s.accessToken);
  return useMutation({
    mutationFn: (input: {
      file: File;
      confidenceThreshold: number;
      bypassCache: boolean;
    }) => {
      const form = new FormData();
      form.append("file", input.file);
      form.append("confidence_threshold", String(input.confidenceThreshold));
      form.append("bypass_cache", input.bypassCache ? "true" : "false");
      return postVisionMultipart<VisionDetectionResponse>(
        "/api/v1/vision/detect",
        form,
        accessToken
      );
    },
  });
}

export function useVisionSegmentMutation() {
  const accessToken = useAuthStore((s) => s.accessToken);
  return useMutation({
    mutationFn: (input: { file: File; bypassCache: boolean }) => {
      const form = new FormData();
      form.append("file", input.file);
      form.append("bypass_cache", input.bypassCache ? "true" : "false");
      return postVisionMultipart<VisionSegmentationResponse>(
        "/api/v1/vision/segment",
        form,
        accessToken
      );
    },
  });
}

export function useVisionDepthMutation() {
  const accessToken = useAuthStore((s) => s.accessToken);
  return useMutation({
    mutationFn: (input: {
      file: File;
      includePreview: boolean;
      bypassCache: boolean;
    }) => {
      const form = new FormData();
      form.append("file", input.file);
      form.append("include_preview_png", input.includePreview ? "true" : "false");
      form.append("bypass_cache", input.bypassCache ? "true" : "false");
      return postVisionMultipart<VisionDepthResponse>(
        "/api/v1/vision/depth",
        form,
        accessToken
      );
    },
  });
}

export function useVisionClusterMetricsQuery() {
  const user = useAuthStore((s) => s.user);
  return useQuery({
    queryKey: ["vision-cluster-metrics", user?.id],
    enabled: isAdminUser(user),
    queryFn: () => apiFetch<VisionClusterMetricsResponse>("/api/v1/vision/metrics"),
    refetchInterval: 15_000,
  });
}
