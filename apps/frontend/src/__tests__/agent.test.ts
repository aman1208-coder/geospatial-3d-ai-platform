import { describe, expect, it } from "vitest";
import {
  buildDemoPointCloud,
  classifyRuntimeMode,
  formatCitationLabel,
  parseSplatBinaryBuffer,
} from "@/lib/agent-utils";

describe("Phase 5 Copilot helpers & lightweight 3D point-cloud parser", () => {
  it("classifies simulated vs live inference honestly", () => {
    const sim = classifyRuntimeMode(true, "aman1208/GeoAdapt-Qwen3.5-4B-PostGIS-Router");
    expect(sim.tone).toBe("amber");
    expect(sim.label).toContain("Offline");

    const live = classifyRuntimeMode(false, "aman1208/GeoAdapt-Qwen3.5-4B-PostGIS-Router");
    expect(live.tone).toBe("emerald");
    expect(live.label).toContain("Live");
  });

  it("formats RAG citation badges cleanly", () => {
    const label = formatCitationLabel({
      citation: "docs/phase4-evaluation-and-ops.md#L76-L79",
      source_path: "docs/phase4-evaluation-and-ops.md",
      section_heading: "Fallback",
      start_line: 76,
      end_line: 79,
      score: 0.42,
      snippet: "900s TTL",
    });
    expect(label).toBe("[docs/phase4-evaluation-and-ops.md#L76-L79] (42% match)");
  });

  it("parses compact 32-byte .splat binary records and builds sample cloud", () => {
    const demo = buildDemoPointCloud(120);
    expect(demo.length).toBe(120);

    const buf = new ArrayBuffer(64); // 2 points x 32 bytes
    const view = new DataView(buf);
    view.setFloat32(0, 1.5, true);
    view.setFloat32(4, -0.5, true);
    view.setFloat32(8, 2.25, true);
    view.setUint8(24, 255);
    view.setUint8(25, 128);
    view.setUint8(26, 64);

    view.setFloat32(32, -2.0, true);
    view.setFloat32(36, 0.75, true);
    view.setFloat32(40, -1.0, true);
    view.setUint8(56, 10);
    view.setUint8(57, 20);
    view.setUint8(58, 30);

    const parsed = parseSplatBinaryBuffer(buf);
    expect(parsed.length).toBe(2);
    expect(parsed[0].x).toBeCloseTo(1.5, 4);
    expect(parsed[0].r).toBe(255);
    expect(parsed[1].z).toBeCloseTo(-1.0, 4);
    expect(parsed[1].b).toBe(30);
  });
});
