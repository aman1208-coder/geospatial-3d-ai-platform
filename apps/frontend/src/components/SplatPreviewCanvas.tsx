"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { buildDemoPointCloud, type Point3D } from "@/lib/agent-utils";

interface SplatPreviewCanvasProps {
  points?: Point3D[] | null;
  sourceLabel?: string;
  isMock?: boolean;
}

export function SplatPreviewCanvas({
  points,
  sourceLabel = "Built-in Sample Corridor Cloud",
  isMock = true,
}: SplatPreviewCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [yaw, setYaw] = useState(0.55);
  const [pitch, setPitch] = useState(0.32);
  const [zoomScale, setZoomScale] = useState(1.0);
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
    const timer = window.setInterval(() => {
      setYaw((prev) => prev + 0.03);
    }, 50);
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
    ctx.fillStyle = "#020617";
    ctx.fillRect(0, 0, w, h);

    // Subtle spatial reference grid
    ctx.strokeStyle = "rgba(51, 65, 85, 0.35)";
    ctx.lineWidth = 1;
    for (let g = 32; g < w; g += 32) {
      ctx.beginPath();
      ctx.moveTo(g, 0);
      ctx.lineTo(g, h);
      ctx.stroke();
    }

    const cosY = Math.cos(yaw);
    const sinY = Math.sin(yaw);
    const cosP = Math.cos(pitch);
    const sinP = Math.sin(pitch);

    const projected: Array<{
      sx: number;
      sy: number;
      depth: number;
      size: number;
      r: number;
      g: number;
      b: number;
    }> = [];

    const camDist = 3.8 / zoomScale;
    const focal = 190 * zoomScale;

    for (const p of normalized) {
      const rx = p.x * cosY - p.z * sinY;
      const rz = p.x * sinY + p.z * cosY;
      const ry = p.y * cosP - rz * sinP;
      const fz = p.y * sinP + rz * cosP + camDist;
      if (fz <= 0.25) {
        continue;
      }
      const sx = w / 2 + (rx * focal) / fz;
      const sy = h / 2 - (ry * focal) / fz;
      const size = Math.max(1.4, Math.min(4.2, (5.8 / fz) * zoomScale));
      projected.push({ sx, sy, depth: fz, size, r: p.r, g: p.g, b: p.b });
    }

    projected.sort((a, b) => b.depth - a.depth);
    for (const pt of projected) {
      ctx.fillStyle = `rgb(${pt.r}, ${pt.g}, ${pt.b})`;
      ctx.beginPath();
      ctx.arc(pt.sx, pt.sy, pt.size, 0, Math.PI * 2);
      ctx.fill();
    }
  }, [normalized, yaw, pitch, zoomScale]);

  return (
    <div className="space-y-1.5 rounded border border-slate-800 bg-slate-950 p-2.5">
      <div className="flex items-center justify-between text-[10px]">
        <span className="font-semibold text-slate-200">
          Interactive 3D Point-Cloud Orbit ({cloud.length.toLocaleString()} pts)
        </span>
        <span
          className={`rounded px-1.5 py-0.5 font-medium ${
            isMock
              ? "border border-amber-600/70 bg-amber-950/70 text-amber-200"
              : "border border-emerald-700/70 bg-emerald-950/70 text-emerald-200"
          }`}
        >
          {isMock ? "CPU Mock / Sample Preview" : "GPU Reconstruction Preview"}
        </span>
      </div>

      <canvas
        ref={canvasRef}
        width={330}
        height={185}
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
        className="w-full cursor-grab rounded border border-slate-800 active:cursor-grabbing"
      />

      <div className="flex items-center justify-between text-[10px] text-slate-400">
        <span className="truncate max-w-[175px]" title={sourceLabel}>
          {sourceLabel} · Drag to orbit
        </span>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setZoomScale((z) => Math.min(2.2, Number((z + 0.2).toFixed(1))))}
            className="rounded border border-slate-700 px-1.5 py-0.5 text-slate-200 hover:bg-slate-800"
          >
            +
          </button>
          <button
            type="button"
            onClick={() => setZoomScale((z) => Math.max(0.6, Number((z - 0.2).toFixed(1))))}
            className="rounded border border-slate-700 px-1.5 py-0.5 text-slate-200 hover:bg-slate-800"
          >
            -
          </button>
          <button
            type="button"
            onClick={() => setAutoRotate((v) => !v)}
            className="rounded border border-slate-700 px-1.5 py-0.5 text-slate-200 hover:bg-slate-800"
          >
            {autoRotate ? "Pause" : "Spin"}
          </button>
        </div>
      </div>
    </div>
  );
}
