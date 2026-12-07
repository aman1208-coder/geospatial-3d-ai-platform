import { describe, expect, it } from "vitest";
import {
  buildJobProgressWsUrl,
  isTerminalJobStatus,
  validateClientZipSelection,
} from "@/lib/ws-client";

describe("Phase 2 3DGS client upload & WebSocket helpers", () => {
  it("validates .zip extension, non-empty size, and max upload limit", () => {
    expect(validateClientZipSelection({ name: "scene.zip", size: 2048 })).toBeNull();
    expect(validateClientZipSelection({ name: "video.mp4", size: 2048 })).toContain(".zip");
    expect(validateClientZipSelection({ name: "empty.zip", size: 10 })).toContain("empty");
    expect(
      validateClientZipSelection({ name: "huge.zip", size: 300 * 1024 * 1024 })
    ).toContain("exceeds maximum size");
  });

  it("constructs authenticated single-use ticket WebSocket URLs cleanly", () => {
    expect(
      buildJobProgressWsUrl("http://localhost:8000/", "job-123", "tok_abc")
    ).toBe("ws://localhost:8000/api/v1/ws/jobs/job-123?ticket=tok_abc");

    expect(
      buildJobProgressWsUrl("https://api.geo.example", "job-456", "t+1")
    ).toBe("wss://api.geo.example/api/v1/ws/jobs/job-456?ticket=t%2B1");
  });

  it("identifies terminal vs active job lifecycle states", () => {
    expect(isTerminalJobStatus("queued")).toBe(false);
    expect(isTerminalJobStatus("running")).toBe(false);
    expect(isTerminalJobStatus("succeeded")).toBe(true);
    expect(isTerminalJobStatus("failed")).toBe(true);
    expect(isTerminalJobStatus("cancelled")).toBe(true);
  });
});
