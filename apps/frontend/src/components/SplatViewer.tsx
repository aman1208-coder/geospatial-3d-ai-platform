"use client";

import { useEffect, useReducer, useRef, useState } from "react";
import {
  DEFAULT_FRAMING,
  INITIAL_VIEWER_STATE,
  applyFraming,
  autoFrameViewer,
  type CameraFraming,
  type FramableViewer,
  friendlyViewerError,
  isWebGLSupported,
  loadSplatScene,
  viewerReducer,
  type SplatFormat,
} from "@/lib/splat-viewer-utils";

interface SplatViewerProps {
  url: string;
  format: SplatFormat;
  label: string;
}

type ViewerHandle = FramableViewer & { dispose(): Promise<void> | void };

/** Client-only WebGL 3D Gaussian Splat viewer (orbit / pan / zoom). Loaded via next/dynamic. */
export default function SplatViewer({ url, format, label }: SplatViewerProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const viewerRef = useRef<ViewerHandle | null>(null);
  const framingRef = useRef<CameraFraming>(DEFAULT_FRAMING);
  const [state, dispatch] = useReducer(viewerReducer, INITIAL_VIEWER_STATE);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    let cancelled = false;

    if (!isWebGLSupported()) {
      dispatch({ type: "fail", message: friendlyViewerError("WebGL unavailable") });
      return;
    }

    void (async () => {
      try {
        dispatch({ type: "start" });
        const lib = await import("@mkkellogg/gaussian-splats-3d");
        if (cancelled) return;
        const viewer = new lib.Viewer({
          rootElement: container,
          cameraUp: [0, -1, 0],
          initialCameraPosition: [...DEFAULT_FRAMING.position],
          initialCameraLookAt: [...DEFAULT_FRAMING.lookAt],
          selfDrivenMode: true,
          useBuiltInControls: true,
          sharedMemoryForWorkers: false,
          gpuAcceleratedSort: false,
        });
        const handle = viewer as unknown as ViewerHandle;
        viewerRef.current = handle;
        const code = format === "splat" ? lib.SceneFormat.Splat : lib.SceneFormat.Ply;
        framingRef.current = DEFAULT_FRAMING;
        await loadSplatScene(
          viewer,
          url,
          code,
          dispatch,
          () => cancelled,
          // Once loaded, frame the scene's bounding box (defaults if bounds are unavailable).
          () => {
            framingRef.current = autoFrameViewer(handle);
          }
        );
      } catch (err) {
        if (!cancelled) dispatch({ type: "fail", message: friendlyViewerError(err) });
      }
    })();

    return () => {
      cancelled = true;
      const viewer = viewerRef.current;
      viewerRef.current = null;
      if (viewer) {
        try {
          void Promise.resolve(viewer.dispose()).catch(() => undefined);
        } catch {
          /* viewer already torn down */
        }
      }
      container.replaceChildren();
    };
  }, [url, format, attempt]);

  function resetCamera() {
    const viewer = viewerRef.current;
    if (!viewer) return;
    // Back to the auto-fitted framing of this scene (or defaults if bounds were unavailable).
    applyFraming(viewer, framingRef.current);
  }

  return (
    <div className="space-y-1.5" data-testid="splat-viewer">
      <div className="relative h-64 w-full overflow-hidden rounded border border-slate-800 bg-black">
        <div ref={containerRef} className="h-full w-full" aria-label={`3D viewer: ${label}`} />
        {state.status === "loading" && (
          <div className="absolute inset-0 flex items-center justify-center bg-black/60 text-[11px] text-sky-300">
            Loading splats… {state.progress}%
          </div>
        )}
        {state.status === "error" && (
          <div
            role="alert"
            className="absolute inset-0 flex flex-col items-center justify-center gap-2 bg-slate-950/95 p-3 text-center text-[11px] text-amber-200"
          >
            <span>{state.message}</span>
            <span className="text-slate-400">
              You can still download the artifact from the links above.
            </span>
            <button
              type="button"
              onClick={() => setAttempt((n) => n + 1)}
              className="rounded border border-slate-600 px-2 py-0.5 text-slate-200 hover:border-sky-500"
            >
              Retry
            </button>
          </div>
        )}
      </div>
      <div className="flex items-center justify-between text-[10px] text-slate-400">
        <span>Drag: orbit · Right-drag: pan · Scroll: zoom</span>
        <button
          type="button"
          onClick={resetCamera}
          disabled={state.status !== "ready"}
          className="rounded border border-slate-700 px-2 py-0.5 text-slate-200 hover:border-sky-500 disabled:opacity-40"
        >
          Reset camera
        </button>
      </div>
    </div>
  );
}
