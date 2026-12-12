import type { AgentCitation, AgentConfirmation } from "@/types/api";
import { validateClientZipSelection } from "@/lib/ws-client";

export const WRITE_TOOL_LABELS: Record<AgentConfirmation["tool"], string> = {
  create_geo_feature: "Create map feature",
  submit_3dgs_job: "Queue 3D reconstruction job",
};

export function citationLabel(c: Pick<AgentCitation, "file_path" | "section_heading">): string {
  return `${c.file_path} › ${c.section_heading}`;
}

export function isConfirmationExpired(
  conf: Pick<AgentConfirmation, "expires_at">,
  nowMs: number = Date.now()
): boolean {
  return conf.expires_at * 1000 <= nowMs;
}

/** Human-readable key/value lines for the approval card (never includes the token). */
export function summarizeConfirmation(
  conf: Pick<AgentConfirmation, "tool" | "arguments">
): Array<{ label: string; value: string }> {
  return Object.entries(conf.arguments)
    .filter(([, v]) => v !== null && v !== undefined && v !== "")
    .map(([k, v]) => ({
      label: k.replace(/_/g, " "),
      value: typeof v === "object" ? JSON.stringify(v) : String(v),
    }));
}

export function validateConfirmationFile(file: { name: string; size: number } | null): string | null {
  if (!file) return "Attach the .zip image archive to approve this job.";
  return validateClientZipSelection(file);
}

export function buildConfirmForm(token: string, approve: boolean, file: File | null): FormData {
  const form = new FormData();
  form.append("confirmation_token", token);
  form.append("approve", approve ? "true" : "false");
  if (file) form.append("file", file);
  return form;
}
