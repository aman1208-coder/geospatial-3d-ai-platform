import type { ArtifactSignedDownloadItem } from "@/types/api";

export type SplatFormat = "splat" | "ply";

export type ViewerState =
  | { status: "idle" }
  | { status: "loading"; progress: number }
  | { status: "ready" }
  | { status: "error"; message: string };

export type ViewerAction =
  | { type: "start" }
  | { type: "progress"; percent: number }
  | { type: "ready" }
  | { type: "fail"; message: string }
  | { type: "reset" };

export const INITIAL_VIEWER_STATE: ViewerState = { status: "idle" };

export function viewerReducer(state: ViewerState, action: ViewerAction): ViewerState {
  switch (action.type) {
    case "start":
      return { status: "loading", progress: 0 };
    case "progress":
      return state.status === "loading"
        ? { status: "loading", progress: Math.max(0, Math.min(100, Math.round(action.percent))) }
        : state;
    case "ready":
      return { status: "ready" };
    case "fail":
      return { status: "error", message: action.message };
    case "reset":
      return INITIAL_VIEWER_STATE;
  }
}

/** Prefer the compact .splat buffer; fall back to the standard .ply. */
export function pickViewableAsset(
  assets: ArtifactSignedDownloadItem[]
): { asset: ArtifactSignedDownloadItem; format: SplatFormat } | null {
  const splat = assets.find((a) => a.artifact_type === "splat");
  if (splat) return { asset: splat, format: "splat" };
  const ply = assets.find((a) => a.artifact_type === "ply");
  if (ply) return { asset: ply, format: "ply" };
  return null;
}

export function isWebGLSupported(
  createCanvas: () => { getContext: (id: string) => unknown } = () =>
    document.createElement("canvas")
): boolean {
  try {
    const canvas = createCanvas();
    return Boolean(canvas.getContext("webgl2") || canvas.getContext("webgl"));
  } catch {
    return false;
  }
}

export function friendlyViewerError(err: unknown): string {
  const raw = err instanceof Error ? err.message : typeof err === "string" ? err : "";
  const low = raw.toLowerCase();
  if (low.includes("403") || low.includes("expired")) {
    return "The signed artifact link expired. Reload the job to get a fresh link.";
  }
  if (low.includes("404")) {
    return "The 3D artifact could not be found in storage.";
  }
  if (low.includes("cors") || low.includes("failed to fetch") || low.includes("networkerror")) {
    return "The browser could not download the artifact (network or CORS issue).";
  }
  if (low.includes("webgl")) {
    return "WebGL is unavailable in this browser.";
  }
  if (low.includes("abort")) {
    return "Loading was cancelled.";
  }
  return raw ? `Could not render this scene: ${raw.slice(0, 160)}` : "Could not render this scene.";
}

export interface SplatViewerLike {
  addSplatScene(
    url: string,
    options?: {
      format?: number;
      showLoadingUI?: boolean;
      progressiveLoad?: boolean;
      onProgress?: (percent: number, label: string, stage: number) => void;
    }
  ): Promise<void>;
  start(): void;
}

/**
 * Loads a splat scene into an already-constructed viewer, reporting state transitions.
 * `formatCode` is the library's SceneFormat enum value (the presigned URL has no extension).
 * Never throws: failures are dispatched as a `fail` action so the UI can show a fallback.
 */
export async function loadSplatScene(
  viewer: SplatViewerLike,
  url: string,
  formatCode: number,
  dispatch: (action: ViewerAction) => void,
  isCancelled: () => boolean = () => false,
  onLoaded?: () => void
): Promise<boolean> {
  dispatch({ type: "start" });
  try {
    await viewer.addSplatScene(url, {
      format: formatCode,
      showLoadingUI: false,
      progressiveLoad: false,
      onProgress: (percent) => {
        if (!isCancelled()) dispatch({ type: "progress", percent });
      },
    });
    if (isCancelled()) return false;
    viewer.start();
    try {
      onLoaded?.(); // e.g. auto-frame the camera; must never break loading
    } catch {
      /* framing is best-effort */
    }
    dispatch({ type: "ready" });
    return true;
  } catch (err) {
    if (!isCancelled()) dispatch({ type: "fail", message: friendlyViewerError(err) });
    return false;
  }
}

/** Default orbit framing used on first load and by "Reset camera". */
export const DEFAULT_CAMERA = {
  up: [0, -1, 0],
  position: [0, -1.5, -5],
  lookAt: [0, 0, 0],
} as const;

// ---------------------------------------------------------------------------
// Scene-bounds camera framing
// ---------------------------------------------------------------------------

export type Vec3 = [number, number, number];

export interface SceneBounds {
  min: Vec3;
  max: Vec3;
}

export interface CameraFraming {
  position: Vec3;
  lookAt: Vec3;
  radius: number;
  /** "bounds" when derived from the loaded scene, "default" for the fallback. */
  source: "bounds" | "default";
}

export interface FramableViewer {
  camera: {
    fov?: number;
    position: { set(x: number, y: number, z: number): void };
  };
  controls: { target: { set(x: number, y: number, z: number): void }; update(): void };
  splatMesh?: {
    getSplatCount(includeSinceLastBuild?: boolean): number;
    getSplatCenter(
      index: number,
      out: { x: number; y: number; z: number },
      applySceneTransform?: boolean
    ): void;
  } | null;
}

/** Unit direction from the scene center to the camera (matches DEFAULT_CAMERA's framing). */
const VIEW_DIRECTION: Vec3 = (() => {
  const [x, y, z] = DEFAULT_CAMERA.position;
  const len = Math.hypot(x, y, z);
  return [x / len, y / len, z / len];
})();

export const DEFAULT_FRAMING: CameraFraming = {
  position: [...DEFAULT_CAMERA.position] as Vec3,
  lookAt: [...DEFAULT_CAMERA.lookAt] as Vec3,
  radius: Math.hypot(...DEFAULT_CAMERA.position),
  source: "default",
};

/** Axis-aligned bounds over (a strided sample of) splat centers. Null when nothing is finite. */
export function computeBoundsFromCenters(
  count: number,
  getCenter: (index: number, out: { x: number; y: number; z: number }) => void,
  maxSamples = 50_000
): SceneBounds | null {
  if (!Number.isFinite(count) || count <= 0) return null;
  const stride = Math.max(1, Math.ceil(count / maxSamples));
  const min: Vec3 = [Infinity, Infinity, Infinity];
  const max: Vec3 = [-Infinity, -Infinity, -Infinity];
  const c = { x: 0, y: 0, z: 0 };
  let seen = 0;
  for (let i = 0; i < count; i += stride) {
    getCenter(i, c);
    if (!Number.isFinite(c.x) || !Number.isFinite(c.y) || !Number.isFinite(c.z)) continue;
    seen += 1;
    min[0] = Math.min(min[0], c.x);
    min[1] = Math.min(min[1], c.y);
    min[2] = Math.min(min[2], c.z);
    max[0] = Math.max(max[0], c.x);
    max[1] = Math.max(max[1], c.y);
    max[2] = Math.max(max[2], c.z);
  }
  return seen === 0 ? null : { min, max };
}

/**
 * Frames the bounding sphere of `bounds` so it fills the vertical field of view.
 * Returns the default framing for null/empty/degenerate bounds.
 */
export function boundsToFraming(bounds: SceneBounds | null, fovDegrees = 50): CameraFraming {
  if (!bounds) return DEFAULT_FRAMING;
  const center: Vec3 = [
    (bounds.min[0] + bounds.max[0]) / 2,
    (bounds.min[1] + bounds.max[1]) / 2,
    (bounds.min[2] + bounds.max[2]) / 2,
  ];
  const radius =
    Math.hypot(
      bounds.max[0] - bounds.min[0],
      bounds.max[1] - bounds.min[1],
      bounds.max[2] - bounds.min[2]
    ) / 2;
  const fov = Number.isFinite(fovDegrees) && fovDegrees > 1 && fovDegrees < 170 ? fovDegrees : 50;
  if (!Number.isFinite(radius) || radius <= 1e-6 || center.some((v) => !Number.isFinite(v))) {
    return DEFAULT_FRAMING;
  }
  const distance = (radius / Math.sin((fov * Math.PI) / 360)) * 1.1; // 10% margin
  return {
    position: [
      center[0] + VIEW_DIRECTION[0] * distance,
      center[1] + VIEW_DIRECTION[1] * distance,
      center[2] + VIEW_DIRECTION[2] * distance,
    ],
    lookAt: center,
    radius,
    source: "bounds",
  };
}

export function applyFraming(viewer: FramableViewer, framing: CameraFraming): void {
  viewer.camera.position.set(...framing.position);
  viewer.controls.target.set(...framing.lookAt);
  viewer.controls.update();
}

/** Computes the loaded scene's bounds and frames the camera; falls back to defaults on any problem. */
export function autoFrameViewer(viewer: FramableViewer): CameraFraming {
  let framing = DEFAULT_FRAMING;
  try {
    const mesh = viewer.splatMesh;
    if (mesh) {
      const count = mesh.getSplatCount(true);
      const bounds = computeBoundsFromCenters(count, (i, out) =>
        mesh.getSplatCenter(i, out, false)
      );
      framing = boundsToFraming(bounds, viewer.camera.fov);
    }
  } catch {
    framing = DEFAULT_FRAMING;
  }
  applyFraming(viewer, framing);
  return framing;
}
