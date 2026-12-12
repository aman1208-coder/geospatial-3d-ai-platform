"use client";

import { useMutation, useQueryClient } from "@tanstack/react-query";
import { ApiRequestError, apiFetch } from "@/lib/api-client";
import { buildConfirmForm } from "@/lib/agent-utils";
import { useAgentStore } from "@/store/agent-store";
import { useAuthStore } from "@/store/auth-store";
import type { AgentChatResponse, AgentConfirmResponse } from "@/types/api";

const API_BASE = (
  process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000"
).replace(/\/$/, "");

export function useAgentChatMutation() {
  const addUserMessage = useAgentStore((s) => s.addUserMessage);
  const receiveChatResponse = useAgentStore((s) => s.receiveChatResponse);
  const addErrorMessage = useAgentStore((s) => s.addErrorMessage);

  return useMutation({
    mutationFn: async (message: string) => {
      addUserMessage(message);
      return apiFetch<AgentChatResponse>("/api/v1/agent/chat", {
        method: "POST",
        body: JSON.stringify({ message }),
      });
    },
    onSuccess: (resp) => receiveChatResponse(resp),
    onError: (err) =>
      addErrorMessage(err instanceof Error ? err.message : "The assistant request failed."),
  });
}

interface ConfirmInput {
  actionId: string;
  token: string;
  approve: boolean;
  file?: File | null;
}

export function useConfirmActionMutation() {
  const queryClient = useQueryClient();
  const setStatus = useAgentStore((s) => s.setConfirmationStatus);

  return useMutation({
    mutationFn: async ({ actionId, token, approve, file }: ConfirmInput) => {
      setStatus(actionId, "submitting");
      const path = `/api/v1/agent/confirm/${encodeURIComponent(actionId)}`;
      if (file) {
        // Multipart: let the browser set the boundary; never send a JSON content-type.
        const accessToken = useAuthStore.getState().accessToken;
        const resp = await fetch(`${API_BASE}${path}`, {
          method: "POST",
          headers: accessToken ? { Authorization: `Bearer ${accessToken}` } : {},
          body: buildConfirmForm(token, approve, file),
        });
        const body = await resp.json().catch(() => null);
        if (!resp.ok) {
          throw new ApiRequestError(
            body?.error?.message || `Confirmation failed (HTTP ${resp.status}).`,
            resp.status,
            body?.error?.code
          );
        }
        return body as AgentConfirmResponse;
      }
      return apiFetch<AgentConfirmResponse>(path, {
        method: "POST",
        body: JSON.stringify({ confirmation_token: token, approve }),
      });
    },
    onSuccess: (resp, vars) => {
      setStatus(vars.actionId, resp.status === "executed" ? "approved" : "rejected");
      if (resp.status === "executed") {
        void queryClient.invalidateQueries({ queryKey: ["features"] });
        void queryClient.invalidateQueries({ queryKey: ["search"] });
        void queryClient.invalidateQueries({ queryKey: ["3dgs-jobs"] });
      }
    },
    onError: (err, vars) => {
      const expired = err instanceof ApiRequestError && err.status === 404;
      const retryable = err instanceof ApiRequestError && err.status === 422;
      setStatus(
        vars.actionId,
        expired ? "expired" : retryable ? "pending" : "error",
        err instanceof Error ? err.message : "Confirmation failed."
      );
    },
  });
}
