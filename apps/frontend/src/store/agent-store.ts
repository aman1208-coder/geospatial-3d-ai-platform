import { create } from "zustand";
import type { AgentChatResponse, AgentCitation, AgentConfirmation } from "@/types/api";

export type ConfirmationStatus =
  | "pending"
  | "submitting"
  | "approved"
  | "rejected"
  | "expired"
  | "error";

export interface AgentMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  citations: AgentCitation[];
  blocked?: boolean;
  confirmationId?: string;
  isError?: boolean;
}

export interface TrackedConfirmation {
  confirmation: AgentConfirmation;
  status: ConfirmationStatus;
  detail?: string;
}

export interface AgentState {
  messages: AgentMessage[];
  confirmations: Record<string, TrackedConfirmation>;
  expandedCitationKey: string | null;
  addUserMessage: (text: string) => void;
  receiveChatResponse: (resp: AgentChatResponse) => void;
  addErrorMessage: (text: string) => void;
  setConfirmationStatus: (actionId: string, status: ConfirmationStatus, detail?: string) => void;
  toggleCitation: (messageId: string, chunkId: string) => void;
  reset: () => void;
}

let counter = 0;
const nextId = () => `m${Date.now().toString(36)}-${(counter += 1)}`;

export const useAgentStore = create<AgentState>()((set) => ({
  messages: [],
  confirmations: {},
  expandedCitationKey: null,
  addUserMessage: (text) =>
    set((s) => ({
      messages: [...s.messages, { id: nextId(), role: "user", text, citations: [] }],
    })),
  receiveChatResponse: (resp) =>
    set((s) => {
      const conf = resp.confirmation;
      return {
        messages: [
          ...s.messages,
          {
            id: nextId(),
            role: "assistant",
            text: resp.answer,
            citations: resp.citations,
            blocked: resp.blocked,
            confirmationId: conf?.action_id,
          },
        ],
        confirmations: conf
          ? { ...s.confirmations, [conf.action_id]: { confirmation: conf, status: "pending" } }
          : s.confirmations,
      };
    }),
  addErrorMessage: (text) =>
    set((s) => ({
      messages: [
        ...s.messages,
        { id: nextId(), role: "assistant", text, citations: [], isError: true },
      ],
    })),
  setConfirmationStatus: (actionId, status, detail) =>
    set((s) => {
      const existing = s.confirmations[actionId];
      if (!existing) return s;
      return {
        confirmations: { ...s.confirmations, [actionId]: { ...existing, status, detail } },
      };
    }),
  toggleCitation: (messageId, chunkId) =>
    set((s) => {
      const key = `${messageId}:${chunkId}`;
      return { expandedCitationKey: s.expandedCitationKey === key ? null : key };
    }),
  reset: () => set({ messages: [], confirmations: {}, expandedCitationKey: null }),
}));
