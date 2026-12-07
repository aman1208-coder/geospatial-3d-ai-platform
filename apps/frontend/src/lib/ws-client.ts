const DEFAULT_MAX_UPLOAD_BYTES = 250 * 1024 * 1024; // 250 MiB

export function validateClientZipSelection(
  file: { name: string; size: number },
  maxBytes = DEFAULT_MAX_UPLOAD_BYTES
): string | null {
  if (!file.name.toLowerCase().endsWith(".zip")) {
    return "Upload must be a .zip archive containing multi-view JPEG/PNG/WebP images.";
  }
  if (file.size <= 22) {
    return "Selected .zip archive is empty.";
  }
  if (file.size > maxBytes) {
    const maxMb = Math.round(maxBytes / (1024 * 1024));
    return `Selected archive exceeds maximum size of ${maxMb} MiB.`;
  }
  return null;
}

export function buildJobProgressWsUrl(
  baseWsUrl: string,
  jobId: string,
  ticket: string
): string {
  const normalized = baseWsUrl
    .trim()
    .replace(/^http:\/\//i, "ws://")
    .replace(/^https:\/\//i, "wss://")
    .replace(/\/$/, "");
  return `${normalized}/api/v1/ws/jobs/${encodeURIComponent(jobId)}?ticket=${encodeURIComponent(
    ticket
  )}`;
}

export function isTerminalJobStatus(status: string): boolean {
  return status === "succeeded" || status === "failed" || status === "cancelled";
}
