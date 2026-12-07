"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { apiFetch } from "@/lib/api-client";
import { buildJobProgressWsUrl, isTerminalJobStatus } from "@/lib/ws-client";
import { useAuthStore } from "@/store/auth-store";
import type {
  FeatureVisibility,
  JobAssetDeliveryResponse,
  JobListResponse,
  JobProgressWsEvent,
  ReconstructionJobItem,
  WsTicketResponse,
} from "@/types/api";

const WS_BASE_URL = process.env.NEXT_PUBLIC_WS_BASE_URL || "ws://localhost:8000";

export function useMyJobsQuery() {
  const userId = useAuthStore((s) => s.user?.id ?? null);
  return useQuery({
    queryKey: ["3dgs-jobs", userId],
    enabled: Boolean(userId),
    queryFn: () => apiFetch<JobListResponse>("/api/v1/jobs?limit=20"),
  });
}

export function useJobPollingFallbackQuery(
  jobId: string | null,
  wsConnected: boolean
) {
  const userId = useAuthStore((s) => s.user?.id ?? null);
  return useQuery({
    queryKey: ["3dgs-job-detail", userId, jobId],
    enabled: Boolean(userId && jobId),
    queryFn: () => apiFetch<ReconstructionJobItem>(`/api/v1/jobs/${jobId}`),
    refetchInterval: (query) => {
      const data = query.state.data;
      if (!data || isTerminalJobStatus(data.status)) {
        return false;
      }
      // Poll HTTP endpoint only when WebSocket stream is disconnected
      return wsConnected ? false : 3000;
    },
  });
}

export function useJobProgressWebSocket(
  jobId: string | null,
  currentStatus: string | undefined
) {
  const queryClient = useQueryClient();
  const userId = useAuthStore((s) => s.user?.id ?? null);
  const [wsConnected, setWsConnected] = useState(false);

  useEffect(() => {
    if (!jobId || !userId || (currentStatus && isTerminalJobStatus(currentStatus))) {
      setWsConnected(false);
      return;
    }

    let cancelled = false;
    let socket: WebSocket | null = null;

    async function connect() {
      try {
        const ticketResp = await apiFetch<WsTicketResponse>("/api/v1/auth/ws-ticket", {
          method: "POST",
        });
        if (cancelled) return;

        const url = buildJobProgressWsUrl(WS_BASE_URL, jobId!, ticketResp.ticket);
        socket = new WebSocket(url);

        socket.onopen = () => {
          if (!cancelled) setWsConnected(true);
        };

        socket.onmessage = (ev) => {
          try {
            const payload = JSON.parse(String(ev.data)) as JobProgressWsEvent;
            if (!payload.job_id) return;
            queryClient.setQueryData<ReconstructionJobItem | undefined>(
              ["3dgs-job-detail", userId, jobId],
              (prev) =>
                prev
                  ? {
                      ...prev,
                      status: payload.status,
                      stage: payload.stage,
                      progress_percent: payload.progress_percent,
                      attempt_count: payload.attempt_count,
                      pipeline_engine: payload.pipeline_engine,
                      pipeline_version: payload.pipeline_version,
                      is_mock: payload.is_mock,
                      error_code: payload.error_code,
                      error_message: payload.error_message,
                      updated_at: payload.updated_at,
                    }
                  : prev
            );
            if (isTerminalJobStatus(payload.status)) {
              void queryClient.invalidateQueries({ queryKey: ["3dgs-jobs", userId] });
              void queryClient.invalidateQueries({
                queryKey: ["3dgs-job-detail", userId, jobId],
              });
            }
          } catch {
            // Ignore non-progress frames
          }
        };

        socket.onerror = () => {
          if (!cancelled) setWsConnected(false);
        };
        socket.onclose = () => {
          if (!cancelled) setWsConnected(false);
        };
      } catch {
        if (!cancelled) setWsConnected(false);
      }
    }

    void connect();
    return () => {
      cancelled = true;
      setWsConnected(false);
      if (socket && socket.readyState <= WebSocket.OPEN) {
        socket.close();
      }
    };
  }, [jobId, userId, currentStatus, queryClient]);

  return { wsConnected };
}

export function useCreateJobMutation() {
  const queryClient = useQueryClient();
  const accessToken = useAuthStore((s) => s.accessToken);
  const apiBase = (
    process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000"
  ).replace(/\/$/, "");

  return useMutation({
    mutationFn: async (input: {
      file: File;
      name: string;
      visibility: FeatureVisibility;
      idempotencyKey: string;
    }) => {
      const form = new FormData();
      form.append("file", input.file);
      form.append("name", input.name);
      form.append("visibility", input.visibility);

      const resp = await fetch(`${apiBase}/api/v1/jobs`, {
        method: "POST",
        headers: {
          ...(accessToken ? { Authorization: `Bearer ${accessToken}` } : {}),
          "Idempotency-Key": input.idempotencyKey,
        },
        body: form,
      });

      const body = await resp.json().catch(() => null);
      if (!resp.ok) {
        const msg =
          body?.error?.message || `Job upload failed with HTTP ${resp.status}`;
        throw new Error(msg);
      }
      return body as ReconstructionJobItem;
    },
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["3dgs-jobs"] });
    },
  });
}

export function useCancelJobMutation() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (jobId: string) =>
      apiFetch<ReconstructionJobItem>(`/api/v1/jobs/${jobId}/cancel`, {
        method: "POST",
      }),
    onSuccess: (updated) => {
      void queryClient.invalidateQueries({ queryKey: ["3dgs-jobs"] });
      void queryClient.invalidateQueries({
        queryKey: ["3dgs-job-detail"],
      });
      return updated;
    },
  });
}

export function useJobSignedAssetsQuery(jobId: string | null, enabled: boolean) {
  const userId = useAuthStore((s) => s.user?.id ?? "anonymous");
  return useQuery({
    queryKey: ["3dgs-job-assets", userId, jobId],
    enabled: Boolean(jobId && enabled),
    queryFn: () =>
      apiFetch<JobAssetDeliveryResponse>(`/api/v1/jobs/${jobId}/assets`),
    staleTime: 60_000,
  });
}
