"use client";

import { Minus, Orbit, Pause, Plus, RotateCcw } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { buildDemoPointCloud, type Point3D } from "@/lib/agent-utils";

interface SplatPreviewCanvasProps {
  points?: Point3D[] | null;
  sourceLabel?: string;
  isMock?: boolean;
}

const LOGICAL_WIDTH = 360;
const LOGICAL_HEIGHT = 215;
const DEFAULT_YAW = 0.55;
const DEFAULT_PITCH = 0.34;
const DEFAULT_ZOOM = 1.0;

interface PreparedCloud {
  count: number;
  x: Float32Array;
  y: Float32Array;
  z: Float32Array;
  coreStyles: string[];
  haloStyles: string[];
  // Reusable scratch buffers to eliminate per-frame heap allocations
  projX: Float32Array;
  projY: Float32Array;
  projZ: Float32Array;
  projSize: Float32Array;
  order: Int32Array;
}

function buildPreparedCloud(cloud: Point3D[]): PreparedCloud {
  const n = cloud.length;
  let minX = Infinity,
    maxX = -Infinity,
    minY = Infinity,
    maxY = -Infinity,
    minZ = Infinity,
    maxZ = -Infinity;

  for (let i = 0; i < n; i++) {
    const p = cloud[i];
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
    if (p.z < minZ) minZ = p.z;
    if (p.z > maxZ) maxZ = p.z;
  }

  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  const cz = (minZ + maxZ) / 2;
  const span = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 0.001);
  const inv = 2.2 / span;

  const x = new Float32Array(n);
  const y = new Float32Array(n);
  const z = new Float32Array(n);
  const coreStyles = new Array<string>(n);
  const haloStyles = new Array<string>(n);

  for (let i = 0; i < n; i++) {
    const p = cloud[i];
    x[i] = (p.x - cx) * inv;
    y[i] = (p.y - cy) * inv;
    z[i] = (p.z - cz) * inv;
    const r = Math.min(255, Math.round(p.r));
    const g = Math.min(255, Math.round(p.g));
    const b = Math.min(255, Math.round(p.b));
    coreStyles[i] = `rgb(${r},${g},${b})`;
    haloStyles[i] = `rgba(${r},${g},${b},0.22)`;
  }

  return {
    count: n,
    x,
    y,
    z,
    coreStyles,
    haloStyles,
    projX: new Float32Array(n),
    projY: new Float32Array(n),
    projZ: new Float32Array(n),
    projSize: new Float32Array(n),
    order: new Int32Array(n),
  };
}

export function SplatPreviewCanvas({
  points,
  sourceLabel = "Built-in Sample Corridor Cloud",
  isMock = true,
}: SplatPreviewCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const bgCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const dprRef = useRef<number>(1);
  const yawRef = useRef<number>(DEFAULT_YAW);
  const pitchRef = useRef<number>(DEFAULT_PITCH);
  const zoomRef = useRef<number>(DEFAULT_ZOOM);
  const autoRotateRef = useRef<boolean>(true);
  const rafIdRef = useRef<number | null>(null);
  const draggingRef = useRef<{ x: number; y: number } | null>(null);

  const [autoRotate, setAutoRotate] = useState(true);

  const cloud = useMemo(
    () => (points && points.length > 0 ? points : buildDemoPointCloud(640)),
    [points]
  );

  const prepared = useMemo(() => buildPreparedCloud(cloud), [cloud]);

  const drawFrame = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = dprRef.current;
    const w = LOGICAL_WIDTH;
    const h = LOGICAL_HEIGHT;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Draw cached cosmic backdrop in one blit instead of recreating radial gradient per frame
    if (bgCanvasRef.current) {
      ctx.drawImage(bgCanvasRef.current, 0, 0, w, h);
    } else {
      ctx.fillStyle = "#020617";
      ctx.fillRect(0, 0, w, h);
    }

    const yaw = yawRef.current;
    const pitch = pitchRef.current;
    const zoomScale = zoomRef.current;
    const cosY = Math.cos(yaw);
    const sinY = Math.sin(yaw);
    const cosP = Math.cos(pitch);
    const sinP = Math.sin(pitch);
    const camDist = 3.9 / zoomScale;
    const focal = 215 * zoomScale;
    const halfW = w * 0.5;
    const halfH = h * 0.5;

    // 3D perspective spatial floor grid (y = -0.95)
    const floorY = -0.95;
    const gridExtent = 1.8;
    const gridStep = 0.45;
    ctx.lineWidth = 1;
    for (let g = -gridExtent; g <= gridExtent + 0.001; g += gridStep) {
      const isAxis = Math.abs(g) < 0.01;
      ctx.strokeStyle = isAxis ? "rgba(34, 211, 238, 0.34)" : "rgba(56, 189, 248, 0.12)";

      // X-parallel line
      const rx1 = g * cosY + gridExtent * sinY;
      const rz1 = g * sinY - gridExtent * cosY;
      const ry1 = floorY * cosP - rz1 * sinP;
      const fz1 = floorY * sinP + rz1 * cosP + camDist;

      const rx2 = g * cosY - gridExtent * sinY;
      const rz2 = g * sinY + gridExtent * cosY;
      const ry2 = floorY * cosP - rz2 * sinP;
      const fz2 = floorY * sinP + rz2 * cosP + camDist;

      if (fz1 > 0.25 && fz2 > 0.25) {
        ctx.beginPath();
        ctx.moveTo(halfW + (rx1 * focal) / fz1, halfH - (ry1 * focal) / fz1);
        ctx.lineTo(halfW + (rx2 * focal) / fz2, halfH - (ry2 * focal) / fz2);
        ctx.stroke();
      }

      // Z-parallel line
      const qx1 = -gridExtent * cosY - g * sinY;
      const qz1 = -gridExtent * sinY + g * cosY;
      const qy1 = floorY * cosP - qz1 * sinP;
      const qfz1 = floorY * sinP + qz1 * cosP + camDist;

      const qx2 = gridExtent * cosY - g * sinY;
      const qz2 = gridExtent * sinY + g * cosY;
      const qy2 = floorY * cosP - qz2 * sinP;
      const qfz2 = floorY * sinP + qz2 * cosP + camDist;

      if (qfz1 > 0.25 && qfz2 > 0.25) {
        ctx.beginPath();
        ctx.moveTo(halfW + (qx1 * focal) / qfz1, halfH - (qy1 * focal) / qfz1);
        ctx.lineTo(halfW + (qx2 * focal) / qfz2, halfH - (qy2 * focal) / qfz2);
        ctx.stroke();
      }
    }

    const { count, x, y, z, coreStyles, haloStyles, projX, projY, projZ, projSize, order } =
      prepared;
    let visibleCount = 0;

    for (let i = 0; i < count; i++) {
      const px = x[i];
      const py = y[i];
      const pz = z[i];

      const rx = px * cosY - pz * sinY;
      const rz = px * sinY + pz * cosY;
      const ry = py * cosP - rz * sinP;
      const fz = py * sinP + rz * cosP + camDist;
      if (fz <= 0.25) continue;

      const sx = halfW + (rx * focal) / fz;
      const sy = halfH - (ry * focal) / fz;
      const size = Math.max(1.5, Math.min(4.6, (6.4 / fz) * zoomScale));

      projX[i] = sx;
      projY[i] = sy;
      projZ[i] = fz;
      projSize[i] = size;
      order[visibleCount++] = i;
    }

    // Back-to-front insertion sort (fast & near-O(n) across smooth small yaw steps)
    for (let k = 1; k < visibleCount; k++) {
      const keyIdx = order[k];
      const keyZ = projZ[keyIdx];
      let j = k - 1;
      while (j >= 0 && projZ[order[j]] < keyZ) {
        order[j + 1] = order[j];
        j--;
      }
      order[j + 1] = keyIdx;
    }

    for (let k = 0; k < visibleCount; k++) {
      const idx = order[k];
      const sx = projX[idx];
      const sy = projY[idx];
      const size = projSize[idx];

      if (size > 2.0) {
        ctx.fillStyle = haloStyles[idx];
        ctx.beginPath();
        ctx.arc(sx, sy, size * 1.85, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.fillStyle = coreStyles[idx];
      ctx.beginPath();
      ctx.arc(sx, sy, size, 0, Math.PI * 2);
      ctx.fill();
    }
  }, [prepared]);

  // Configure capped-DPR backing canvas and cached radial backdrop once
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const cappedDpr =
      typeof window !== "undefined" ? Math.min(window.devicePixelRatio || 1, 1.5) : 1;
    dprRef.current = cappedDpr;
    canvas.width = Math.round(LOGICAL_WIDTH * cappedDpr);
    canvas.height = Math.round(LOGICAL_HEIGHT * cappedDpr);

    const bg = document.createElement("canvas");
    bg.width = LOGICAL_WIDTH;
    bg.height = LOGICAL_HEIGHT;
    const bctx = bg.getContext("2d");
    if (bctx) {
      const grad = bctx.createRadialGradient(
        LOGICAL_WIDTH * 0.5,
        LOGICAL_HEIGHT * 0.45,
        16,
        LOGICAL_WIDTH * 0.5,
        LOGICAL_HEIGHT * 0.5,
        LOGICAL_WIDTH * 0.72
      );
      grad.addColorStop(0, "#0b1936");
      grad.addColorStop(0.6, "#040a1a");
      grad.addColorStop(1, "#020617");
      bctx.fillStyle = grad;
      bctx.fillRect(0, 0, LOGICAL_WIDTH, LOGICAL_HEIGHT);
      bgCanvasRef.current = bg;
    }

    drawFrame();
  }, [drawFrame]);

  // Zero-React-rerender requestAnimationFrame loop with automatic tab-visibility pause
  useEffect(() => {
    autoRotateRef.current = autoRotate;
    const reduced =
      typeof window !== "undefined" &&
      window.matchMedia &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    const stopLoop = () => {
      if (rafIdRef.current !== null) {
        window.cancelAnimationFrame(rafIdRef.current);
        rafIdRef.current = null;
      }
    };

    let lastTs = performance.now();
    const tick = (ts: number) => {
      if (!autoRotateRef.current || document.hidden || reduced) {
        rafIdRef.current = null;
        return;
      }
      const dt = Math.min(0.05, (ts - lastTs) / 1000);
      lastTs = ts;
      yawRef.current += dt * 0.55;
      drawFrame();
      rafIdRef.current = window.requestAnimationFrame(tick);
    };

    const startIfActive = () => {
      stopLoop();
      if (autoRotateRef.current && !document.hidden && !reduced) {
        lastTs = performance.now();
        rafIdRef.current = window.requestAnimationFrame(tick);
      } else {
        drawFrame();
      }
    };

    const handleVisibility = () => {
      if (document.hidden) {
        stopLoop();
      } else {
        startIfActive();
      }
    };

    startIfActive();
    document.addEventListener("visibilitychange", handleVisibility);

    return () => {
      stopLoop();
      document.removeEventListener("visibilitychange", handleVisibility);
    };
  }, [autoRotate, drawFrame]);

  return (
    <div className="glass-card spatial-card-hover space-y-2 rounded-xl p-2.5">
      <div className="flex items-center justify-between gap-2 text-[10px]">
        <span className="font-semibold tracking-tight text-slate-100">
          Interactive 3D Point-Cloud Orbit
        </span>
        <span
          className={`rounded-full border px-2 py-0.5 font-medium ${
            isMock
              ? "border-amber-500/45 bg-amber-950/70 text-amber-200"
              : "border-emerald-500/45 bg-emerald-950/70 text-emerald-200"
          }`}
        >
          {isMock ? "CPU Mock / Sample Preview" : "GPU Reconstruction Preview"}
        </span>
      </div>

      <div className="relative overflow-hidden rounded-xl border border-white/10 bg-slate-950">
        <canvas
          ref={canvasRef}
          onPointerDown={(e) => {
            if (autoRotateRef.current) {
              autoRotateRef.current = false;
              setAutoRotate(false);
            }
            draggingRef.current = { x: e.clientX, y: e.clientY };
          }}
          onPointerMove={(e) => {
            if (!draggingRef.current) return;
            const dx = e.clientX - draggingRef.current.x;
            const dy = e.clientY - draggingRef.current.y;
            draggingRef.current = { x: e.clientX, y: e.clientY };
            yawRef.current += dx * 0.012;
            pitchRef.current = Math.max(-1.3, Math.min(1.3, pitchRef.current + dy * 0.012));
            drawFrame();
          }}
          onPointerUp={() => {
            draggingRef.current = null;
          }}
          onPointerLeave={() => {
            draggingRef.current = null;
          }}
          onWheel={(e) => {
            e.preventDefault();
            const step = e.deltaY < 0 ? 0.12 : -0.12;
            zoomRef.current = Math.max(0.6, Math.min(2.4, zoomRef.current + step));
            drawFrame();
          }}
          style={{ aspectRatio: `${LOGICAL_WIDTH} / ${LOGICAL_HEIGHT}` }}
          className="block w-full cursor-grab active:cursor-grabbing"
        />

        {/* Sleek translucent overlay telemetry bar */}
        <div className="pointer-events-none absolute inset-x-2 bottom-2 flex items-center justify-between rounded-lg border border-white/10 bg-slate-950/75 px-2.5 py-1 text-[10px] text-slate-300">
          <span className="tabular-nums font-medium text-cyan-300">
            {cloud.length.toLocaleString()} pts
          </span>
          <span className="truncate max-w-[205px] text-slate-400" title={sourceLabel}>
            Drag orbit · Scroll zoom
          </span>
        </div>
      </div>

      <div className="flex items-center justify-between text-[10px] text-slate-400">
        <span className="truncate max-w-[195px]" title={sourceLabel}>
          {sourceLabel}
        </span>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            title="Zoom in"
            onClick={() => {
              zoomRef.current = Math.min(2.4, Number((zoomRef.current + 0.2).toFixed(1)));
              drawFrame();
            }}
            className="inline-flex h-6 w-6 items-center justify-center rounded-lg border border-white/10 bg-white/5 text-slate-200 transition-colors hover:bg-white/10 hover:text-cyan-200"
          >
            <Plus className="h-3 w-3" />
          </button>
          <button
            type="button"
            title="Zoom out"
            onClick={() => {
              zoomRef.current = Math.max(0.6, Number((zoomRef.current - 0.2).toFixed(1)));
              drawFrame();
            }}
            className="inline-flex h-6 w-6 items-center justify-center rounded-lg border border-white/10 bg-white/5 text-slate-200 transition-colors hover:bg-white/10 hover:text-cyan-200"
          >
            <Minus className="h-3 w-3" />
          </button>
          <button
            type="button"
            title="Reset camera angle"
            onClick={() => {
              yawRef.current = DEFAULT_YAW;
              pitchRef.current = DEFAULT_PITCH;
              zoomRef.current = DEFAULT_ZOOM;
              drawFrame();
            }}
            className="inline-flex h-6 w-6 items-center justify-center rounded-lg border border-white/10 bg-white/5 text-slate-200 transition-colors hover:bg-white/10 hover:text-cyan-200"
          >
            <RotateCcw className="h-3 w-3" />
          </button>
          <button
            type="button"
            onClick={() => setAutoRotate((v) => !v)}
            className={`inline-flex h-6 items-center gap-1 rounded-lg border px-2 font-medium transition-colors ${
              autoRotate
                ? "border-cyan-400/40 bg-cyan-500/15 text-cyan-200"
                : "border-white/10 bg-white/5 text-slate-300 hover:bg-white/10"
            }`}
          >
            {autoRotate ? <Pause className="h-3 w-3" /> : <Orbit className="h-3 w-3" />}
            {autoRotate ? "Pause" : "Orbit"}
          </button>
        </div>
      </div>
    </div>
  );
}
