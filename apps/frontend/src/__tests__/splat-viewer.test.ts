import { describe, expect, it, vi } from "vitest";
import {
  INITIAL_VIEWER_STATE,
  friendlyViewerError,
  isWebGLSupported,
  loadSplatScene,
  pickViewableAsset,
  viewerReducer,
  type ViewerAction,
  type ViewerState,
} from "@/lib/splat-viewer-utils";
import type { ArtifactSignedDownloadItem } from "@/types/api";

function asset(type: "ply" | "splat" | "other", id = type): ArtifactSignedDownloadItem {
  return {
    id,
    artifact_type: type as ArtifactSignedDownloadItem["artifact_type"],
    content_type: "application/octet-stream",
    size_bytes: 3200,
    sha256: "0".repeat(64),
    gaussian_count: 100,
    pipeline_engine: "cpu-mock-splatfacto",
    pipeline_version: "1",
    is_mock: true,
    created_at: "2026-12-01T00:00:00Z",
    download_url: `https://cdn.test/${id}`,
    expires_in_seconds: 300,
    cache_control: "private",
    delivery_mode: "presigned",
  };
}

function run(actions: ViewerAction[]): ViewerState {
  return actions.reduce(viewerReducer, INITIAL_VIEWER_STATE);
}

describe("3DGS viewer asset selection", () => {
  it("prefers .splat, falls back to .ply, otherwise nothing", () => {
    expect(pickViewableAsset([asset("ply"), asset("splat")])?.format).toBe("splat");
    expect(pickViewableAsset([asset("ply")])?.format).toBe("ply");
    expect(pickViewableAsset([asset("other")])).toBeNull();
    expect(pickViewableAsset([])).toBeNull();
  });
});

describe("3DGS viewer state machine", () => {
  it("idle -> loading -> ready with clamped progress", () => {
    expect(run([{ type: "start" }, { type: "progress", percent: 250 }])).toEqual({
      status: "loading",
      progress: 100,
    });
    expect(run([{ type: "start" }, { type: "ready" }])).toEqual({ status: "ready" });
  });

  it("ignores progress when not loading and recovers via reset", () => {
    expect(run([{ type: "progress", percent: 50 }])).toEqual({ status: "idle" });
    expect(run([{ type: "fail", message: "x" }, { type: "reset" }])).toEqual({ status: "idle" });
  });
});

describe("loadSplatScene loader and fallback", () => {
  it("loads, starts the render loop and reports ready", async () => {
    const actions: ViewerAction[] = [];
    const viewer = {
      addSplatScene: vi.fn(async (_url: string, opts?: { onProgress?: (p: number, l: string, s: number) => void }) => {
        opts?.onProgress?.(55, "loading", 0);
      }),
      start: vi.fn(),
    };
    const ok = await loadSplatScene(viewer, "https://cdn.test/a", 1, (a) => actions.push(a));
    expect(ok).toBe(true);
    expect(viewer.addSplatScene).toHaveBeenCalledWith(
      "https://cdn.test/a",
      expect.objectContaining({ format: 1, showLoadingUI: false })
    );
    expect(viewer.start).toHaveBeenCalledOnce();
    expect(actions.map((a) => a.type)).toEqual(["start", "progress", "ready"]);
  });

  it("falls back to an error state with a friendly message and never throws", async () => {
    const actions: ViewerAction[] = [];
    const viewer = {
      addSplatScene: vi.fn(async () => {
        throw new Error("Fetch failed with status 403");
      }),
      start: vi.fn(),
    };
    const ok = await loadSplatScene(viewer, "https://cdn.test/a", 1, (a) => actions.push(a));
    expect(ok).toBe(false);
    expect(viewer.start).not.toHaveBeenCalled();
    const last = actions[actions.length - 1];
    expect(last.type).toBe("fail");
    expect(last.type === "fail" && last.message).toContain("expired");
  });

  it("stays silent after cancellation (unmount / url change)", async () => {
    const actions: ViewerAction[] = [];
    const viewer = { addSplatScene: vi.fn(async () => undefined), start: vi.fn() };
    const ok = await loadSplatScene(viewer, "u", 0, (a) => actions.push(a), () => true);
    expect(ok).toBe(false);
    expect(viewer.start).not.toHaveBeenCalled();
    expect(actions.map((a) => a.type)).toEqual(["start"]);
  });
});

describe("WebGL detection and error mapping", () => {
  it("detects missing WebGL support", () => {
    expect(isWebGLSupported(() => ({ getContext: () => null }))).toBe(false);
    expect(isWebGLSupported(() => ({ getContext: (id: string) => (id === "webgl2" ? {} : null) }))).toBe(true);
    expect(
      isWebGLSupported(() => {
        throw new Error("no canvas");
      })
    ).toBe(false);
  });

  it("maps common failures to readable messages", () => {
    expect(friendlyViewerError(new Error("HTTP 404"))).toContain("not be found");
    expect(friendlyViewerError(new Error("Failed to fetch"))).toContain("network");
    expect(friendlyViewerError("WebGL unavailable")).toContain("WebGL");
    expect(friendlyViewerError(undefined)).toBe("Could not render this scene.");
  });
});

import {
  DEFAULT_FRAMING,
  applyFraming,
  autoFrameViewer,
  boundsToFraming,
  computeBoundsFromCenters,
  type FramableViewer,
} from "@/lib/splat-viewer-utils";

function fakeViewer(centers: Array<[number, number, number]> | null, fov = 50) {
  const calls = { position: [] as number[][], target: [] as number[][], updates: 0 };
  const viewer: FramableViewer = {
    camera: {
      fov,
      position: { set: (x, y, z) => calls.position.push([x, y, z]) },
    },
    controls: {
      target: { set: (x, y, z) => calls.target.push([x, y, z]) },
      update: () => {
        calls.updates += 1;
      },
    },
    splatMesh: centers
      ? {
          getSplatCount: () => centers.length,
          getSplatCenter: (i, out) => {
            [out.x, out.y, out.z] = centers[i];
          },
        }
      : null,
  };
  return { viewer, calls };
}

describe("scene-bounds camera framing", () => {
  it("computes bounds, skipping non-finite centers and sampling large scenes", () => {
    const pts: Array<[number, number, number]> = [
      [0, 0, 0],
      [10, 4, -2],
      [Number.NaN, 1, 1],
      [-2, -6, 8],
    ];
    const b = computeBoundsFromCenters(pts.length, (i, o) => {
      [o.x, o.y, o.z] = pts[i];
    });
    expect(b).toEqual({ min: [-2, -6, -2], max: [10, 4, 8] });
    expect(computeBoundsFromCenters(0, () => undefined)).toBeNull();
    let visited = 0;
    computeBoundsFromCenters(1_000_000, (_i, o) => {
      visited += 1;
      o.x = o.y = o.z = 1;
    }, 1000);
    expect(visited).toBeLessThanOrEqual(1000);
  });

  it("frames the bounding sphere: look-at is the center and distance scales with radius", () => {
    const small = boundsToFraming({ min: [-1, -1, -1], max: [1, 1, 1] });
    const big = boundsToFraming({ min: [-10, -10, -10], max: [10, 10, 10] });
    expect(small.source).toBe("bounds");
    expect(small.lookAt).toEqual([0, 0, 0]);
    const dist = (f: typeof small) => Math.hypot(...f.position);
    expect(dist(big)).toBeCloseTo(dist(small) * 10, 5);
    // Camera sits far enough to see the whole sphere within the FOV (+10% margin).
    expect(dist(small)).toBeGreaterThan(small.radius / Math.sin((50 * Math.PI) / 360));
    const off = boundsToFraming({ min: [100, 0, 0], max: [102, 2, 2] });
    expect(off.lookAt).toEqual([101, 1, 1]);
  });

  it("falls back to defaults for null, empty (zero-size) or invalid bounds", () => {
    expect(boundsToFraming(null)).toBe(DEFAULT_FRAMING);
    expect(boundsToFraming({ min: [1, 1, 1], max: [1, 1, 1] })).toBe(DEFAULT_FRAMING);
    expect(boundsToFraming({ min: [0, 0, 0], max: [Number.POSITIVE_INFINITY, 1, 1] })).toBe(
      DEFAULT_FRAMING
    );
  });

  it("autoFrameViewer moves the camera to the scene and reset re-applies that framing", () => {
    const { viewer, calls } = fakeViewer([
      [0, 0, 0],
      [4, 0, 0],
      [0, 4, 0],
      [0, 0, 4],
    ]);
    const framing = autoFrameViewer(viewer);
    expect(framing.source).toBe("bounds");
    expect(calls.target[0]).toEqual([2, 2, 2]);
    expect(calls.position).toHaveLength(1);
    expect(calls.updates).toBe(1);
    // User orbits away, then presses Reset: the same auto-fit framing is restored.
    applyFraming(viewer, framing);
    expect(calls.position[1]).toEqual(calls.position[0]);
    expect(calls.target[1]).toEqual(calls.target[0]);
  });

  it("falls back to default coordinates when bounds are unavailable or the mesh throws", () => {
    const none = fakeViewer(null);
    expect(autoFrameViewer(none.viewer)).toBe(DEFAULT_FRAMING);
    expect(none.calls.position[0]).toEqual([...DEFAULT_FRAMING.position]);
    expect(none.calls.target[0]).toEqual([...DEFAULT_FRAMING.lookAt]);

    const broken = fakeViewer([[1, 2, 3]]);
    broken.viewer.splatMesh!.getSplatCenter = () => {
      throw new Error("buffer disposed");
    };
    expect(autoFrameViewer(broken.viewer)).toBe(DEFAULT_FRAMING);
    expect(broken.calls.updates).toBe(1);
  });

  it("loadSplatScene runs the framing hook after start and tolerates hook errors", async () => {
    const order: string[] = [];
    const viewer = {
      addSplatScene: vi.fn(async () => undefined),
      start: vi.fn(() => order.push("start")),
    };
    const actions: ViewerAction[] = [];
    const ok = await loadSplatScene(viewer, "u", 1, (a) => actions.push(a), () => false, () => {
      order.push("frame");
      throw new Error("bad bounds");
    });
    expect(ok).toBe(true);
    expect(order).toEqual(["start", "frame"]);
    expect(actions[actions.length - 1].type).toBe("ready");
  });
});
