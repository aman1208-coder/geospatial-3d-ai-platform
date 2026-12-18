"use client";

import { Activity, Eye, Layers, Mountain, Scan } from "lucide-react";
import { useState, type FormEvent } from "react";
import {
  useVisionClusterMetricsQuery,
  useVisionDepthMutation,
  useVisionDetectMutation,
  useVisionSegmentMutation,
} from "@/hooks/use-vision";
import {
  formatRatioPercent,
  validateClientVisionImage,
} from "@/lib/vision-utils";
import { isAdminUser, useAuthStore } from "@/store/auth-store";
import type { VisionModelTrace, VisionTask } from "@/types/api";

function ModelTraceBadge({ trace, warning }: { trace: VisionModelTrace; warning: string | null }) {
  return (
    <div className="glass-card spatial-card-hover space-y-1.5 rounded-xl p-2.5 text-[10px] text-slate-300">
      {trace.is_mock && (
        <div className="rounded-lg border border-amber-500/45 bg-amber-950/65 p-1.5 text-amber-200">
          {warning ||
            "SYNTHETIC DEV RUNTIME: Pretrained weights not mounted; untrained pipeline verification output."}
        </div>
      )}
      <div className="flex items-center justify-between gap-2 font-medium text-slate-100">
        <span className="truncate">{trace.model_id}</span>
        <span className="shrink-0 text-cyan-300 tabular-nums">
          {trace.inference_ms.toFixed(1)} ms ·{" "}
          {trace.cached ? "Cache Hit" : "Computed"}
        </span>
      </div>
      <div className="text-slate-400 tabular-nums">
        Version: {trace.model_version} · SHA256: {trace.weights_sha256.slice(0, 12)}
      </div>
      <div className="text-slate-400">
        Backend: {trace.backend} ({trace.device}) · Preproc: {trace.preprocessing_hash}
      </div>
    </div>
  );
}

export function VisionPanel() {
  const user = useAuthStore((s) => s.user);
  const [task, setTask] = useState<VisionTask>("detect");
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [confThreshold, setConfThreshold] = useState(0.25);
  const [includeDepthPreview, setIncludeDepthPreview] = useState(true);
  const [bypassCache, setBypassCache] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const detectMut = useVisionDetectMutation();
  const segmentMut = useVisionSegmentMutation();
  const depthMut = useVisionDepthMutation();
  const metricsQuery = useVisionClusterMetricsQuery();

  if (!user) {
    return (
      <div className="glass-card rounded-xl p-3 text-slate-400">
        Sign in to run YOLO11 detection, SegFormer semantic segmentation, and Depth Anything V2 analysis.
      </div>
    );
  }

  const isRunning =
    detectMut.isPending || segmentMut.isPending || depthMut.isPending;

  async function handleRunInference(ev: FormEvent) {
    ev.preventDefault();
    setErrorMsg(null);
    if (!imageFile) {
      setErrorMsg("Select a JPEG, PNG, or WebP image (max 15 MiB).");
      return;
    }
    const validationErr = validateClientVisionImage(imageFile);
    if (validationErr) {
      setErrorMsg(validationErr);
      return;
    }

    try {
      if (task === "detect") {
        await detectMut.mutateAsync({
          file: imageFile,
          confidenceThreshold: confThreshold,
          bypassCache,
        });
      } else if (task === "segment") {
        await segmentMut.mutateAsync({ file: imageFile, bypassCache });
      } else {
        await depthMut.mutateAsync({
          file: imageFile,
          includePreview: includeDepthPreview,
          bypassCache,
        });
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Vision request failed.");
    }
  }

  return (
    <div className="space-y-3">
      <form
        onSubmit={(e) => void handleRunInference(e)}
        className="glass-card space-y-2.5 rounded-xl p-3"
      >
        <div className="flex items-center gap-1.5">
          <Eye className="h-3.5 w-3.5 text-cyan-300" />
          <h3 className="font-semibold tracking-tight text-slate-100">
            Computer Vision Inference
          </h3>
        </div>

        <div className="grid grid-cols-3 gap-1.5 rounded-xl border border-white/10 bg-slate-950/60 p-1">
          {(
            [
              ["detect", "YOLO11", Scan],
              ["segment", "SegFormer", Layers],
              ["depth", "Depth V2", Mountain],
            ] as const
          ).map(([id, label, TaskIcon]) => (
            <button
              key={id}
              type="button"
              onClick={() => setTask(id)}
              className={`inline-flex items-center justify-center gap-1 rounded-lg py-1.5 text-[11px] font-medium transition-all ${
                task === id
                  ? "border border-cyan-400/40 bg-cyan-500/20 text-cyan-200 shadow-[0_0_14px_-6px_rgba(34,211,238,0.65)]"
                  : "border border-transparent text-slate-400 hover:bg-white/5 hover:text-slate-200"
              }`}
            >
              <TaskIcon className="h-3 w-3" />
              {label}
            </button>
          ))}
        </div>

        {errorMsg && (
          <p className="rounded-lg border border-rose-500/40 bg-rose-950/60 p-2 text-rose-200">
            {errorMsg}
          </p>
        )}

        <input
          type="file"
          accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
          onChange={(e) => setImageFile(e.target.files?.[0] ?? null)}
          className="w-full text-[11px] text-slate-300 file:mr-2 file:rounded-lg file:border file:border-white/10 file:bg-white/5 file:px-2.5 file:py-1 file:text-xs file:font-medium file:text-cyan-300 hover:file:bg-white/10"
        />

        {task === "detect" && (
          <div>
            <label className="flex justify-between text-[11px] text-slate-400 tabular-nums">
              <span>Confidence Threshold</span>
              <span className="font-medium text-cyan-300">{confThreshold.toFixed(2)}</span>
            </label>
            <input
              type="range"
              min={0.05}
              max={0.95}
              step={0.05}
              value={confThreshold}
              onChange={(e) => setConfThreshold(Number(e.target.value))}
              className="w-full accent-cyan-400"
            />
          </div>
        )}

        {task === "depth" && (
          <label className="flex items-center gap-2 text-[11px] text-slate-300">
            <input
              type="checkbox"
              checked={includeDepthPreview}
              onChange={(e) => setIncludeDepthPreview(e.target.checked)}
              className="rounded border-white/20 bg-slate-900 accent-cyan-400"
            />
            Generate Inferno colormap preview PNG
          </label>
        )}

        <label className="flex items-center gap-2 text-[11px] text-slate-400">
          <input
            type="checkbox"
            checked={bypassCache}
            onChange={(e) => setBypassCache(e.target.checked)}
            className="rounded border-white/20 bg-slate-900 accent-cyan-400"
          />
          Bypass version-aware cache
        </label>

        <button
          type="submit"
          disabled={isRunning}
          className="btn-spatial-primary w-full py-1.5"
        >
          {isRunning ? "Running Inference..." : "Analyze Image"}
        </button>
      </form>

      {task === "detect" && detectMut.data && (
        <div className="glass-card space-y-2 rounded-xl p-3">
          <ModelTraceBadge
            trace={detectMut.data.model_trace}
            warning={detectMut.data.warning}
          />
          <div className="font-medium text-slate-100 tabular-nums">
            Detections ({detectMut.data.count}) · {detectMut.data.image_width}x
            {detectMut.data.image_height}px
          </div>
          <ul className="spatial-scroll max-h-40 space-y-1 overflow-y-auto text-[11px] text-slate-300">
            {detectMut.data.detections.map((d, i) => (
              <li
                key={i}
                className="flex justify-between rounded-lg border border-white/5 bg-slate-950/65 px-2.5 py-1.5 tabular-nums"
              >
                <span>{d.class_name}</span>
                <span className="font-medium text-cyan-300">
                  {formatRatioPercent(d.confidence)}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {task === "segment" && segmentMut.data && (
        <div className="glass-card space-y-2 rounded-xl p-3">
          <ModelTraceBadge
            trace={segmentMut.data.model_trace}
            warning={segmentMut.data.warning}
          />
          <div className="font-medium text-slate-100">
            Dominant: {segmentMut.data.dominant_class}
          </div>
          <ul className="space-y-1 text-[11px] text-slate-300">
            {segmentMut.data.classes.map((c) => (
              <li
                key={c.class_id}
                className="flex justify-between rounded-lg border border-white/5 bg-slate-950/65 px-2.5 py-1.5 tabular-nums"
              >
                <span>{c.class_name}</span>
                <span className="font-medium text-cyan-300">
                  {formatRatioPercent(c.area_ratio)}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {task === "depth" && depthMut.data && (
        <div className="glass-card space-y-2.5 rounded-xl p-3">
          <ModelTraceBadge
            trace={depthMut.data.model_trace}
            warning={depthMut.data.warning}
          />
          <div className="grid grid-cols-3 gap-1.5 text-center text-[11px] tabular-nums">
            <div className="glass-card spatial-card-hover rounded-lg p-1.5">
              <div className="text-[10px] text-slate-400">Min</div>
              <div className="font-semibold text-slate-100">
                {depthMut.data.stats.min_depth.toFixed(2)}
              </div>
            </div>
            <div className="glass-card spatial-card-hover rounded-lg p-1.5">
              <div className="text-[10px] text-slate-400">Mean</div>
              <div className="font-semibold text-cyan-300">
                {depthMut.data.stats.mean_depth.toFixed(2)}
              </div>
            </div>
            <div className="glass-card spatial-card-hover rounded-lg p-1.5">
              <div className="text-[10px] text-slate-400">p95</div>
              <div className="font-semibold text-indigo-300">
                {depthMut.data.stats.p95_depth.toFixed(2)}
              </div>
            </div>
          </div>
          {depthMut.data.preview_png_base64 && (
            // eslint-disable-next-line @next/next/no-img-element
            <img
              src={`data:image/png;base64,${depthMut.data.preview_png_base64}`}
              alt="Monocular depth colormap preview"
              className="w-full rounded-xl border border-white/10 shadow-lg"
            />
          )}
        </div>
      )}

      {isAdminUser(user) && metricsQuery.data && (
        <div className="glass-card space-y-1.5 rounded-xl p-2.5 text-[11px]">
          <div className="inline-flex items-center gap-1.5 font-medium text-slate-100 tabular-nums">
            <Activity className="h-3.5 w-3.5 text-cyan-300" />
            CV Worker Pool ({metricsQuery.data.load_balancer.healthy_workers}/
            {metricsQuery.data.load_balancer.total_workers} healthy)
          </div>
          {metricsQuery.data.worker_telemetry.map((w) => (
            <div
              key={w.worker_url}
              className="rounded-lg border border-white/10 bg-slate-950/65 p-2 text-[10px]"
            >
              <div className="font-medium text-cyan-300">
                {w.worker_url} ({w.status})
              </div>
              {w.telemetry && (
                <div className="mt-1 text-slate-400 tabular-nums">
                  Cache hit ratio:{" "}
                  {formatRatioPercent(w.telemetry.cache.hit_ratio)} · Detect p95:{" "}
                  {w.telemetry.tasks.detect?.p95_ms ?? 0} ms
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
