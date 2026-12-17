import type { AgentCitation } from "@/types/api";

export interface Point3D {
  x: number;
  y: number;
  z: number;
  r: number;
  g: number;
  b: number;
}

export function classifyRuntimeMode(isSimulated: boolean, modelId?: string): {
  label: string;
  tone: "amber" | "emerald";
  detail: string;
} {
  if (isSimulated) {
    return {
      label: "Offline GeoAdapt Simulator",
      tone: "amber",
      detail: `Simulated local planner (${modelId || "offline"}) — attach vLLM/Ollama GPU endpoint for live weights.`,
    };
  }
  return {
    label: "Live OpenAI-Compatible Inference",
    tone: "emerald",
    detail: `Live model endpoint (${modelId || "GeoAdapt-Qwen3.5-4B"})`,
  };
}

export function formatCitationLabel(cite: AgentCitation): string {
  const pct = Math.round(Math.min(1, Math.max(0, cite.score)) * 100);
  return `[${cite.citation}] (${pct}% match)`;
}

/**
 * Parse compact 32-byte `.splat` binary records:
 *   - 3 x float32 LE: XYZ coordinates (12 bytes)
 *   - 3 x float32 LE: scaleXYZ (12 bytes)
 *   - 4 x uint8: RGBA (4 bytes)
 *   - 4 x uint8: rotation quaternion (4 bytes)
 */
export function parseSplatBinaryBuffer(
  buffer: ArrayBuffer,
  maxPoints = 3500
): Point3D[] {
  const stride = 32;
  const totalCount = Math.floor(buffer.byteLength / stride);
  if (totalCount <= 0) {
    return [];
  }
  const view = new DataView(buffer);
  const step = Math.max(1, Math.floor(totalCount / maxPoints));
  const points: Point3D[] = [];

  for (let i = 0; i < totalCount && points.length < maxPoints; i += step) {
    const off = i * stride;
    const x = view.getFloat32(off, true);
    const y = view.getFloat32(off + 4, true);
    const z = view.getFloat32(off + 8, true);
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
      continue;
    }
    const r = view.getUint8(off + 24);
    const g = view.getUint8(off + 25);
    const b = view.getUint8(off + 26);
    points.push({ x, y, z, r, g, b });
  }
  return points;
}

/**
 * Deterministic lightweight urban street-corridor sample point cloud for instant preview
 * on machines without an uploaded `.splat` artifact.
 */
export function buildDemoPointCloud(numPoints = 640): Point3D[] {
  const pts: Point3D[] = [];
  for (let i = 0; i < numPoints; i += 1) {
    const t = i / numPoints;
    if (i < numPoints * 0.5) {
      // Road corridor + dashed centerline
      const laneOffset = ((i % 7) - 3) * 0.35;
      const roadZ = (t * 2.0 - 0.5) * 4.5;
      const isCenter = i % 7 === 3;
      pts.push({
        x: laneOffset,
        y: -0.6,
        z: roadZ,
        r: isCenter ? 250 : 94,
        g: isCenter ? 204 : 114,
        b: isCenter ? 21 : 138,
      });
    } else {
      // Flanking corridor buildings
      const side = i % 2 === 0 ? -1.8 : 1.8;
      const h = ((i * 17) % 100) / 55.0;
      const zPos = (((i * 29) % 100) / 100.0 - 0.5) * 4.2;
      pts.push({
        x: side + ((i % 5) - 2) * 0.08,
        y: -0.55 + h,
        z: zPos,
        r: side < 0 ? 56 : 16,
        g: side < 0 ? 189 : 185,
        b: side < 0 ? 248 : 129,
      });
    }
  }
  return pts;
}
