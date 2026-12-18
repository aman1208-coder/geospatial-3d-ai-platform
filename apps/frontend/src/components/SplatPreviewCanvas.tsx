"use client";

import { Minus, Orbit, Pause, Plus, RotateCcw } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { buildDemoPointCloud, type Point3D } from "@/lib/agent-utils";

interface SplatPreviewCanvasProps {
  points?: Point3D[] | null;
  sourceLabel?: string;
  isMock?: boolean;
}

const DEFAULT_YAW = 0.55;
const DEFAULT_PITCH = 0.34;
const DEFAULT_ZOOM = 1.0;

export function SplatPreviewCanvas({
  points,
  sourceLabel = "Built-in Sample Corridor Cloud",
  isMock = true,
}: SplatPreviewCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [yaw, setYaw] = useState(DEFAULT_YAW);
  const [pitch, setPitch] = useState(DEFAULT_PITCH);
  const [zoomScale, setZoomScale] = useState(DEFAULT_ZOOM);
  const [autoRotate, setAutoRotate] = useState(true);
  const draggingRef = useRef<{ x: number; y: number } | null>(null);

  const cloud = useMemo(
    () => (points && points.length > 0 ? points : buildDemoPointCloud(640)),
    [points]
  );

  // Normalize cloud bounds to centered unit radius for clean orbit camera
  const normalized = useMemo(() => {
    let minX = Infinity,
      maxX = -Infinity,
      minY = Infinity,
      maxY = -Infinity,
      minZ = Infinity,
      maxZ = -Infinity;
    for (const p of cloud) {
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
    return cloud.map((p) => ({
      x: (p.x - cx) * inv,
      y: (p.y - cy) * inv,
      z: (p.z - cz) * inv,
      r: p.r,
      g: p.g,
      b: p.b,
    }));
  }, [cloud]);

  useEffect(() => {
    if (!autoRotate) {
      return;
    }
    if (
      typeof window !== "undefined" &&
      window.matchMedia &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches
    ) {
      return;
    }
    const timer = window.setInterval(() => {
      setYaw((prev) => prev + 0.025);
    }, 45);
    return () => window.clearInterval(timer);
  }, [autoRotate]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) {
      return;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      return;
    }

    const w = canvas.width;
    const h = canvas.height;

    // Deep spatial backdrop gradient
    const bgGrad = ctx.createRadialGradient(w * 0.5, h * 0.45, 16, w * 0.5, h * 0.5, w * 0.72);
    bgGrad.addColorStop(0, "#0b1936");
    bgGrad.addColorStop(0.6, "#040a1a");
    bgGrad.addColorStop(1, "#020617");
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, w, h);

    const cosY = Math.cos(yaw);
    const sinY = Math.sin(yaw);
    const cosP = Math.cos(pitch);
    const sinP = Math.sin(pitch);

    const camDist = 3.9 / zoomScale;
    const focal = 215 * zoomScale;

    const projectPoint = (x: number, y: number, z: number) => {
      const rx = x * cosY - z * sinY;
      const rz = x * sinY + z * cosY;
      const ry = y * cosP - rz * sinP;
      const fz = y * sinP + rz * cosP + camDist;
      if (fz <= 0.25) {
        return null;
      }
      return {
        sx: w / 2 + (rx * focal) / fz,
        sy: h / 2 - (ry * focal) / fz,
        fz,
      };
    };

    // 3D perspective spatial floor grid (y = -0.95)
    const floorY = -0.95;
    const gridExtent = 1.8;
    const gridStep = 0.45;
    ctx.lineWidth = 1;
    for (let g = -gridExtent; g <= gridExtent + 0.001; g += gridStep) {
      const isAxis = Math.abs(g) < 0.01;
      ctx.strokeStyle = isAxis ? "rgba(34, 211, 238, 0.34)" : "rgba(56, 189, 248, 0.12)";

      const p1 = projectPoint(g, floorY, -gridExtent);
      const p2 = projectPoint(g, floorY, gridExtent);
      if (p1 && p2) {
        ctx.beginPath();
        ctx.moveTo(p1.sx, p1.sy);
        ctx.lineTo(p2.sx, p2.sy);
        ctx.stroke();
      }

      const q1 = projectPoint(-gridExtent, floorY, g);
      const q2 = projectPoint(gridExtent, floorY, g);
      if (q1 && q2) {
        ctx.beginPath();
        ctx.moveTo(q1.sx, q1.sy);
        ctx.lineTo(q2.sx, q2.sy);
        ctx.stroke();
      }
    }

    const projected: Array<{
      sx: number;
      sy: number;
      depth: number;
      size: number;
      alpha: number;
      r: number;
      g: number;
      b: number;
    }> = [];

    for (const p of normalized) {
      const proj = projectPoint(p.x, p.y, p.z);
      if (!proj) {
        continue;
      }
      const size = Math.max(1.5, Math.min(4.6, (6.4 / proj.fz) * zoomScale));
      const depthNorm = Math.max(0.35, Math.min(1.0, 4.4 / Math.max(proj.fz, 1.5)));
      projected.push({
        sx: proj.sx,
        sy: proj.sy,
        depth: proj.fz,
        size,
        alpha: depthNorm,
        r: Math.min(255, Math.round(p.r * (0.7 + 0.35 * depthNorm))),
        g: Math.min(255, Math.round(p.g * (0.7 + 0.35 * depthNorm))),
        b: Math.min(255, Math.round(p.b * (0.7 + 0.35 * depthNorm))),
      });
    }

    projected.sort((a, b) => b.depth - a.depth);
    for (const pt of projected) {
      // Soft radial splat halo for foreground splats
      if (pt.size > 1.9) {
        ctx.fillStyle = `rgba(${pt.r}, ${pt.g}, ${pt.b}, ${(pt.alpha * 0.24).toFixed(2)})`;
        ctx.beginPath();
        ctx.arc(pt.sx, pt.sy, pt.size * 1.9, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.fillStyle = `rgba(${pt.r}, ${pt.g}, ${pt.b}, ${pt.alpha.toFixed(2)})`;
      ctx.beginPath();
      ctx.arc(pt.sx, pt.sy, pt.size, 0, Math.PI * 2);
      ctx.fill();
    }
  }, [normalized, yaw, pitch, zoomScale]);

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
          width={360}
          height={215}
          onPointerDown={(e) => {
            setAutoRotate(false);
            draggingRef.current = { x: e.clientX, y: e.clientY };
          }}
          onPointerMove={(e) => {
            if (!draggingRef.current) {
              return;
            }
            const dx = e.clientX - draggingRef.current.x;
            const dy = e.clientY - draggingRef.current.y;
            draggingRef.current = { x: e.clientX, y: e.clientY };
            setYaw((prev) => prev + dx * 0.012);
            setPitch((prev) => Math.max(-1.3, Math.min(1.3, prev + dy * 0.012)));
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
            setZoomScale((z) =>
              Math.max(0.6, Math.min(2.4, Number((z + step).toFixed(2))))
            );
          }}
          className="block w-full cursor-grab active:cursor-grabbing"
        />

        {/* Sleek translucent overlay telemetry bar */}
        <div className="pointer-events-none absolute inset-x-2 bottom-2 flex items-center justify-between rounded-lg border border-white/10 bg-slate-950/70 px-2.5 py-1 text-[10px] text-slate-300 backdrop-blur-md">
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
            onClick={() => setZoomScale((z) => Math.min(2.4, Number((z + 0.2).toFixed(1))))}
            className="inline-flex h-6 w-6 items-center justify-center rounded-lg border border-white/10 bg-white/5 text-slate-200 transition-colors hover:bg-white/10 hover:text-cyan-200"
          >
            <Plus className="h-3 w-3" />
          </button>
          <button
            type="button"
            title="Zoom out"
            onClick={() => setZoomScale((z) => Math.max(0.6, Number((z - 0.2).toFixed(1))))}
            className="inline-flex h-6 w-6 items-center justify-center rounded-lg border border-white/10 bg-white/5 text-slate-200 transition-colors hover:bg-white/10 hover:text-cyan-200"
          >
            <Minus className="h-3 w-3" />
          </button>
          <button
            type="button"
            title="Reset camera angle"
            onClick={() => {
              setYaw(DEFAULT_YAW);
              setPitch(DEFAULT_PITCH);
              setZoomScale(DEFAULT_ZOOM);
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
