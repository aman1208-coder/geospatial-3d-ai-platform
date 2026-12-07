"use client";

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
    <div className="space-y-1.5 rounded border border-slate-800 bg-slate-900/70 p-2 text-[10px] text-slate-300">
      {trace.is_mock && (
        <div className="rounded border border-amber-600/80 bg-amber-950/80 p-1.5 text-amber-200">
          {warning ||
            "SYNTHETIC DEV RUNTIME: Pretrained weights not mounted; untrained pipeline verification output."}
        </div>
      )}
      <div className="flex items-center justify-between font-medium text-slate-200">
        <span>{trace.model_id}</span>
        <span>
          {trace.inference_ms.toFixed(1)} ms ·{" "}
          {trace.cached ? "Cache Hit" : "Computed"}
        </span>
      </div>
      <div className="text-slate-400">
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
      <div className="rounded border border-slate-800 bg-slate-950 p-3 text-slate-400">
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
        className="space-y-2.5 rounded border border-slate-800 bg-slate-950 p-3"
      >
        <h3 className="font-semibold text-slate-200">
          Computer Vision Inference
        </h3>

        <div className="grid grid-cols-3 gap-1.5">
          {(
            [
              ["detect", "YOLO11"],
              ["segment", "SegFormer"],
              ["depth", "Depth V2"],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => setTask(id)}
              className={`rounded border py-1 text-[11px] font-medium ${
                task === id
                  ? "border-sky-500 bg-sky-950/60 text-sky-200"
                  : "border-slate-800 bg-slate-900 text-slate-400"
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        {errorMsg && (
          <p className="rounded border border-red-800 bg-red-950/60 p-2 text-red-200">
            {errorMsg}
          </p>
        )}

        <input
          type="file"
          accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
          onChange={(e) => setImageFile(e.target.files?.[0] ?? null)}
          className="w-full text-[11px] text-slate-300 file:mr-2 file:rounded file:border-0 file:bg-slate-800 file:px-2.5 file:py-1 file:text-xs file:text-sky-300"
        />

        {task === "detect" && (
          <div>
            <label className="flex justify-between text-[11px] text-slate-400">
              <span>Confidence Threshold</span>
              <span>{confThreshold.toFixed(2)}</span>
            </label>
            <input
              type="range"
              min={0.05}
              max={0.95}
              step={0.05}
              value={confThreshold}
              onChange={(e) => setConfThreshold(Number(e.target.value))}
              className="w-full"
            />
          </div>
        )}

        {task === "depth" && (
          <label className="flex items-center gap-2 text-[11px] text-slate-300">
            <input
              type="checkbox"
              checked={includeDepthPreview}
              onChange={(e) => setIncludeDepthPreview(e.target.checked)}
            />
            Generate Inferno colormap preview PNG
          </label>
        )}

        <label className="flex items-center gap-2 text-[11px] text-slate-400">
          <input
            type="checkbox"
            checked={bypassCache}
            onChange={(e) => setBypassCache(e.target.checked)}
          />
          Bypass version-aware cache
        </label>

        <button
          type="submit"
          disabled={isRunning}
          className="w-full rounded bg-indigo-600 py-1.5 font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
        >
          {isRunning ? "Running Inference..." : "Analyze Image"}
        </button>
      </form>

      {task === "detect" && detectMut.data && (
        <div className="space-y-2 rounded border border-slate-800 bg-slate-950 p-3">
          <ModelTraceBadge
            trace={detectMut.data.model_trace}
            warning={detectMut.data.warning}
          />
          <div className="font-medium text-slate-200">
            Detections ({detectMut.data.count}) · {detectMut.data.image_width}x
            {detectMut.data.image_height}px
          </div>
          <ul className="max-h-40 space-y-1 overflow-y-auto text-[11px] text-slate-300">
            {detectMut.data.detections.map((d, i) => (
              <li
                key={i}
                className="flex justify-between rounded bg-slate-900 px-2 py-1"
              >
                <span>{d.class_name}</span>
                <span className="text-sky-300">
                  {formatRatioPercent(d.confidence)}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {task === "segment" && segmentMut.data && (
        <div className="space-y-2 rounded border border-slate-800 bg-slate-950 p-3">
          <ModelTraceBadge
            trace={segmentMut.data.model_trace}
            warning={segmentMut.data.warning}
          />
          <div className="font-medium text-slate-200">
            Dominant: {segmentMut.data.dominant_class}
          </div>
          <ul className="space-y-1 text-[11px] text-slate-300">
            {segmentMut.data.classes.map((c) => (
              <li
                key={c.class_id}
                className="flex justify-between rounded bg-slate-900 px-2 py-1"
              >
                <span>{c.class_name}</span>
                <span>{formatRatioPercent(c.area_ratio)}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {task === "depth" && depthMut.data && (
        <div className="space-y-2 rounded border border-slate-800 bg-slate-950 p-3">
          <ModelTraceBadge
            trace={depthMut.data.model_trace}
            warning={depthMut.data.warning}
          />
          <div className="grid grid-cols-3 gap-1.5 text-center text-[11px]">
            <div className="rounded bg-slate-900 p-1.5">
              <div className="text-slate-400">Min</div>
              <div>{depthMut.data.stats.min_depth.toFixed(2)}</div>
            </div>
            <div className="rounded bg-slate-900 p-1.5">
              <div className="text-slate-400">Mean</div>
              <div>{depthMut.data.stats.mean_depth.toFixed(2)}</div>
            </div>
            <div className="rounded bg-slate-900 p-1.5">
              <div className="text-slate-400">p95</div>
              <div>{depthMut.data.stats.p95_depth.toFixed(2)}</div>
            </div>
          </div>
          {depthMut.data.preview_png_base64 && (
            // eslint-disable-next-line @next/next/no-img-element
            <img
              src={`data:image/png;base64,${depthMut.data.preview_png_base64}`}
              alt="Monocular depth colormap preview"
              className="w-full rounded border border-slate-800"
            />
          )}
        </div>
      )}

      {isAdminUser(user) && metricsQuery.data && (
        <div className="space-y-1.5 rounded border border-slate-800 bg-slate-950 p-2.5 text-[11px]">
          <div className="font-medium text-slate-200">
            CV Worker Pool ({metricsQuery.data.load_balancer.healthy_workers}/
            {metricsQuery.data.load_balancer.total_workers} healthy)
          </div>
          {metricsQuery.data.worker_telemetry.map((w) => (
            <div key={w.worker_url} className="rounded bg-slate-900 p-2 text-[10px]">
              <div className="font-medium text-sky-300">
                {w.worker_url} ({w.status})
              </div>
              {w.telemetry && (
                <div className="mt-1 text-slate-400">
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
