"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import { apiFetch } from "@/lib/api-client";
import { useAuthStore } from "@/store/auth-store";
import type {
  AgentChatResponse,
  AgentConfirmResponse,
  AgentToolsCatalogResponse,
  GeoAdaptBenchmarkReport,
} from "@/types/api";

export function useAgentToolsQuery() {
  return useQuery({
    queryKey: ["agent-tools-catalog"],
    queryFn: () => apiFetch<AgentToolsCatalogResponse>("/api/v1/agent/tools", {}, false),
    staleTime: 60_000,
    retry: 1,
  });
}

export function useAgentBenchmarksQuery() {
  return useQuery({
    queryKey: ["agent-geoadapt-benchmarks"],
    queryFn: () =>
      apiFetch<GeoAdaptBenchmarkReport>("/api/v1/agent/benchmarks", {}, false),
    staleTime: 300_000,
    retry: 1,
  });
}

export function useAgentChatMutation() {
  const user = useAuthStore((s) => s.user);
  return useMutation({
    mutationFn: (message: string) =>
      apiFetch<AgentChatResponse>(
        "/api/v1/agent/chat",
        {
          method: "POST",
          body: JSON.stringify({ message }),
        },
        Boolean(user)
      ),
  });
}

export function useAgentConfirmMutation() {
  return useMutation({
    mutationFn: (payload: {
      tool_name: string;
      arguments: Record<string, unknown>;
      confirmation_token: string;
    }) =>
      apiFetch<AgentConfirmResponse>(
        "/api/v1/agent/confirm",
        {
          method: "POST",
          body: JSON.stringify(payload),
        },
        true
      ),
  });
}
