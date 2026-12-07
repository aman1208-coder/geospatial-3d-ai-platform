const DEFAULT_MAX_VISION_BYTES = 15 * 1024 * 1024; // 15 MiB
const ALLOWED_VISION_EXTS = [".jpg", ".jpeg", ".png", ".webp"];

export function validateClientVisionImage(
  file: { name: string; size: number },
  maxBytes = DEFAULT_MAX_VISION_BYTES
): string | null {
  const lower = file.name.toLowerCase();
  if (!ALLOWED_VISION_EXTS.some((ext) => lower.endsWith(ext))) {
    return "Image must be a JPEG, PNG, or WebP file.";
  }
  if (file.size < 16) {
    return "Selected image file is empty.";
  }
  if (file.size > maxBytes) {
    const mb = Math.round(maxBytes / (1024 * 1024));
    return `Selected image exceeds maximum limit of ${mb} MiB.`;
  }
  return null;
}

export function formatRatioPercent(ratio: number): string {
  return `${(Math.min(1, Math.max(0, ratio)) * 100).toFixed(1)}%`;
}
