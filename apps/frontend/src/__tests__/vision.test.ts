import { describe, expect, it } from "vitest";
import {
  formatRatioPercent,
  validateClientVisionImage,
} from "@/lib/vision-utils";

describe("Phase 3 Vision client image validation & formatters", () => {
  it("accepts JPEG/PNG/WebP under 15 MiB and rejects invalid extensions or sizes", () => {
    expect(validateClientVisionImage({ name: "frame.jpg", size: 4096 })).toBeNull();
    expect(validateClientVisionImage({ name: "tile.webp", size: 8192 })).toBeNull();
    expect(validateClientVisionImage({ name: "clip.mp4", size: 4096 })).toContain(
      "JPEG, PNG, or WebP"
    );
    expect(validateClientVisionImage({ name: "empty.png", size: 4 })).toContain(
      "empty"
    );
    expect(
      validateClientVisionImage({ name: "huge.png", size: 20 * 1024 * 1024 })
    ).toContain("exceeds maximum limit");
  });

  it("formats confidence and area ratios as clamped percentages", () => {
    expect(formatRatioPercent(0.874)).toBe("87.4%");
    expect(formatRatioPercent(1.2)).toBe("100.0%");
    expect(formatRatioPercent(-0.1)).toBe("0.0%");
  });
});
