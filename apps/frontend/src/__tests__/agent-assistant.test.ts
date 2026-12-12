import { beforeEach, describe, expect, it } from "vitest";
import {
  buildConfirmForm,
  citationLabel,
  isConfirmationExpired,
  summarizeConfirmation,
  validateConfirmationFile,
} from "@/lib/agent-utils";
import { useAgentStore } from "@/store/agent-store";
import type { AgentChatResponse, AgentConfirmation } from "@/types/api";

const conf: AgentConfirmation = {
  action_id: "act-1",
  tool: "create_geo_feature",
  arguments: { name: "Cafe", category: "food", longitude: 77.2, latitude: 28.6, description: null },
  confirmation_token: "tok-tok-tok-tok-tok-tok",
  expires_at: 2_000_000_000,
  requires_file: false,
};

function response(over: Partial<AgentChatResponse> = {}): AgentChatResponse {
  return {
    answer: "Smart routing falls back to OSRM.",
    citations: [
      {
        file_path: "docs/phase4-evaluation-and-ops.md",
        section_heading: "Fallback",
        chunk_id: "c1",
        score: 0.42,
        doc_sha256: "a".repeat(64),
        snippet: "Deterministic fallback to Phase 1 OSRM.",
      },
    ],
    tool_calls: [{ name: "query_platform_docs", ok: true, kind: "read" }],
    confirmation: null,
    blocked: false,
    llm: "mock-llm",
    ...over,
  };
}

describe("AI assistant store", () => {
  beforeEach(() => useAgentStore.getState().reset());

  it("tracks user and assistant messages with citations", () => {
    const s = useAgentStore.getState();
    s.addUserMessage("How does fallback work?");
    s.receiveChatResponse(response());
    const { messages } = useAgentStore.getState();
    expect(messages.map((m) => m.role)).toEqual(["user", "assistant"]);
    expect(messages[1].citations[0].chunk_id).toBe("c1");
    expect(messages[1].confirmationId).toBeUndefined();
  });

  it("toggles a clickable citation open and closed (one at a time)", () => {
    const s = useAgentStore.getState();
    s.receiveChatResponse(response());
    const msgId = useAgentStore.getState().messages[0].id;
    s.toggleCitation(msgId, "c1");
    expect(useAgentStore.getState().expandedCitationKey).toBe(`${msgId}:c1`);
    s.toggleCitation(msgId, "c1");
    expect(useAgentStore.getState().expandedCitationKey).toBeNull();
  });

  it("a proposed write creates a pending confirmation and never auto-approves", () => {
    useAgentStore
      .getState()
      .receiveChatResponse(response({ citations: [], confirmation: conf }));
    const state = useAgentStore.getState();
    expect(state.messages[0].confirmationId).toBe("act-1");
    expect(state.confirmations["act-1"].status).toBe("pending");
  });

  it("walks approve and reject status transitions; unknown ids are ignored", () => {
    const s = useAgentStore.getState();
    s.receiveChatResponse(response({ confirmation: conf }));
    s.setConfirmationStatus("act-1", "submitting");
    expect(useAgentStore.getState().confirmations["act-1"].status).toBe("submitting");
    s.setConfirmationStatus("act-1", "approved");
    expect(useAgentStore.getState().confirmations["act-1"].status).toBe("approved");
    s.setConfirmationStatus("act-1", "error", "boom");
    expect(useAgentStore.getState().confirmations["act-1"].detail).toBe("boom");
    const before = useAgentStore.getState().confirmations;
    s.setConfirmationStatus("missing", "approved");
    expect(useAgentStore.getState().confirmations).toBe(before);
  });

  it("records blocked (exfiltration) answers and errors distinctly", () => {
    const s = useAgentStore.getState();
    s.receiveChatResponse(response({ blocked: true, citations: [], answer: "I can't share that." }));
    s.addErrorMessage("Cannot reach API Gateway.");
    const { messages } = useAgentStore.getState();
    expect(messages[0].blocked).toBe(true);
    expect(messages[1].isError).toBe(true);
  });
});

describe("assistant helpers", () => {
  it("formats citation labels and confirmation summaries without leaking the token", () => {
    expect(citationLabel({ file_path: "docs/a.md", section_heading: "X > Y" })).toBe(
      "docs/a.md › X > Y"
    );
    const rows = summarizeConfirmation(conf);
    expect(rows.map((r) => r.label)).toEqual(["name", "category", "longitude", "latitude"]);
    expect(JSON.stringify(rows)).not.toContain("tok-tok");
  });

  it("detects expired confirmations", () => {
    expect(isConfirmationExpired({ expires_at: 100 }, 101_000)).toBe(true);
    expect(isConfirmationExpired({ expires_at: 100 }, 99_000)).toBe(false);
  });

  it("requires a valid zip for 3DGS approvals", () => {
    expect(validateConfirmationFile(null)).toContain("Attach");
    expect(validateConfirmationFile({ name: "scene.txt", size: 1024 })).not.toBeNull();
    expect(validateConfirmationFile({ name: "scene.zip", size: 1024 })).toBeNull();
  });

  it("builds multipart confirmation forms", () => {
    const file = new File([new Uint8Array([80, 75, 3, 4])], "scene.zip", { type: "application/zip" });
    const form = buildConfirmForm("tok", true, file);
    expect(form.get("confirmation_token")).toBe("tok");
    expect(form.get("approve")).toBe("true");
    expect((form.get("file") as File).name).toBe("scene.zip");
    expect(buildConfirmForm("tok", false, null).get("file")).toBeNull();
  });
});
