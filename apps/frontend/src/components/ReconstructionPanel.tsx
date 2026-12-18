"use client";

import { Box, Cpu, Download, Orbit, UploadCloud, XCircle } from "lucide-react";
import { useState, type FormEvent } from "react";
import { SplatPreviewCanvas } from "@/components/SplatPreviewCanvas";
import {
  useCancelJobMutation,
  useCreateJobMutation,
  useJobPollingFallbackQuery,
  useJobProgressWebSocket,
  useJobSignedAssetsQuery,
  useMyJobsQuery,
} from "@/hooks/use-3dgs-jobs";
import { parseSplatBinaryBuffer, type Point3D } from "@/lib/agent-utils";
import { isTerminalJobStatus, validateClientZipSelection } from "@/lib/ws-client";
import { canPublishPublicFeatures, useAuthStore } from "@/store/auth-store";
import type { FeatureVisibility } from "@/types/api";

export function ReconstructionPanel() {
  const user = useAuthStore((s) => s.user);
  const [sceneName, setSceneName] = useState("");
  const [visibility, setVisibility] = useState<FeatureVisibility>("private");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [idempotencyKey, setIdempotencyKey] = useState<string>(() =>
    typeof crypto !== "undefined" && "randomUUID" in crypto
      ? crypto.randomUUID()
      : `idem-${Date.now()}`
  );
  const [formError, setFormError] = useState<string | null>(null);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [loadedCloud, setLoadedCloud] = useState<{
    points: Point3D[];
    label: string;
    isMock: boolean;
  } | null>(null);
  const [previewErr, setPreviewErr] = useState<string | null>(null);

  const jobsQuery = useMyJobsQuery();
  const createMutation = useCreateJobMutation();
  const cancelMutation = useCancelJobMutation();

  const jobs = jobsQuery.data?.items ?? [];
  const activeJobId = selectedJobId ?? jobs[0]?.id ?? null;
  const listMatch = jobs.find((j) => j.id === activeJobId);

  const { wsConnected } = useJobProgressWebSocket(activeJobId, listMatch?.status);
  const detailQuery = useJobPollingFallbackQuery(activeJobId, wsConnected);
  const activeJob = detailQuery.data ?? listMatch ?? null;

  const assetsQuery = useJobSignedAssetsQuery(
    activeJob?.id ?? null,
    activeJob?.status === "succeeded"
  );

  if (!user) {
    return (
      <div className="space-y-3">
        <div className="glass-card rounded-xl p-3 text-slate-400">
          Sign in to upload multi-view image archives and run asynchronous 3D Gaussian Splatting jobs.
        </div>
        <SplatPreviewCanvas
          sourceLabel="Sample Corridor Cloud (Demo)"
          isMock={true}
        />
      </div>
    );
  }

  async function handleLoadSplatPreview(downloadUrl: string, jobName: string, isMockJob: boolean) {
    setPreviewErr(null);
    try {
      const resp = await fetch(downloadUrl);
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status} loading .splat asset`);
      }
      const buf = await resp.arrayBuffer();
      const pts = parseSplatBinaryBuffer(buf);
      if (pts.length === 0) {
        throw new Error("No valid 32-byte Gaussian splat records found.");
      }
      setLoadedCloud({
        points: pts,
        label: `${jobName} (.splat)`,
        isMock: isMockJob,
      });
    } catch (err) {
      setPreviewErr(err instanceof Error ? err.message : "Failed to preview .splat.");
    }
  }

  async function handleUpload(ev: FormEvent) {
    ev.preventDefault();
    setFormError(null);
    if (!selectedFile) {
      setFormError("Select a .zip archive containing at least 3 images.");
      return;
    }
    const clientErr = validateClientZipSelection(selectedFile);
    if (clientErr) {
      setFormError(clientErr);
      return;
    }
    try {
      const created = await createMutation.mutateAsync({
        file: selectedFile,
        name: sceneName.trim(),
        visibility: canPublishPublicFeatures(user) ? visibility : "private",
        idempotencyKey,
      });
      setSelectedJobId(created.id);
      setSceneName("");
      setSelectedFile(null);
      setIdempotencyKey(
        typeof crypto !== "undefined" && "randomUUID" in crypto
          ? crypto.randomUUID()
          : `idem-${Date.now()}`
      );
    } catch (err) {
      setFormError(err instanceof Error ? err.message : "Upload failed.");
    }
  }

  return (
    <div className="space-y-3">
      <form
        onSubmit={(e) => void handleUpload(e)}
        className="glass-card space-y-2.5 rounded-xl p-3"
      >
        <div className="flex items-center gap-1.5">
          <UploadCloud className="h-3.5 w-3.5 text-cyan-300" />
          <h3 className="font-semibold tracking-tight text-slate-100">
            New 3D Gaussian Splatting Job
          </h3>
        </div>
        <p className="text-[11px] text-slate-400">
          Upload a .zip of JPEG/PNG/WebP images (+ optional COLMAP poses). Engine: Nerfstudio{" "}
          <code className="text-cyan-300">splatfacto</code> (Apache-2.0).
        </p>

        {formError && (
          <p className="rounded-lg border border-rose-500/40 bg-rose-950/60 p-2 text-rose-200">
            {formError}
          </p>
        )}

        <input
          required
          placeholder="Scene name (e.g., Campus North Survey)"
          value={sceneName}
          onChange={(e) => setSceneName(e.target.value)}
          className="glass-input w-full text-xs"
        />

        <select
          value={canPublishPublicFeatures(user) ? visibility : "private"}
          disabled={!canPublishPublicFeatures(user)}
          onChange={(e) => setVisibility(e.target.value as FeatureVisibility)}
          className="glass-input w-full text-xs disabled:opacity-60"
        >
          <option value="private">Private (5-min presigned URLs only)</option>
          <option value="public">Public CDN-cacheable (editor/admin)</option>
        </select>

        <input
          type="file"
          accept=".zip,application/zip"
          onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
          className="w-full text-[11px] text-slate-300 file:mr-2 file:rounded-lg file:border file:border-white/10 file:bg-white/5 file:px-2.5 file:py-1 file:text-xs file:font-medium file:text-cyan-300 hover:file:bg-white/10"
        />

        <button
          type="submit"
          disabled={createMutation.isPending}
          className="btn-spatial-primary w-full py-1.5"
        >
          {createMutation.isPending ? "Validating & Queueing..." : "Queue 3DGS Reconstruction"}
        </button>
      </form>

      {activeJob && (
        <div className="glass-card spatial-card-hover space-y-2.5 rounded-xl p-3">
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 font-semibold tracking-tight text-slate-100">
              <Box className="h-3.5 w-3.5 text-cyan-300" />
              {activeJob.name}
            </span>
            <span className="rounded-full border border-cyan-400/35 bg-cyan-500/15 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-cyan-200">
              {activeJob.status}
            </span>
          </div>

          {!isTerminalJobStatus(activeJob.status) && (
            <div className="text-[10px] text-slate-400">
              Live updates:{" "}
              {wsConnected ? (
                <span className="text-emerald-400">WebSocket Connected</span>
              ) : (
                <span className="text-amber-300">HTTP Polling Fallback (3s)</span>
              )}
            </div>
          )}

          <div className="h-2 w-full overflow-hidden rounded-full bg-slate-900/90 ring-1 ring-white/10">
            <div
              className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-indigo-400 shadow-[0_0_10px_rgba(34,211,238,0.65)] transition-all duration-300"
              style={{ width: `${activeJob.progress_percent}%` }}
            />
          </div>
          <div className="flex items-center justify-between text-[11px] text-slate-400 tabular-nums">
            <span>Stage: {activeJob.stage}</span>
            <span className="font-medium text-cyan-300">{activeJob.progress_percent}%</span>
          </div>

          <div className="flex items-center gap-1.5 text-[10px] text-slate-400 tabular-nums">
            <Cpu className="h-3 w-3 text-slate-400" />
            <span>
              Engine: {activeJob.pipeline_engine} ({activeJob.pipeline_version}) · Images:{" "}
              {activeJob.image_count}
            </span>
          </div>

          {activeJob.is_mock && (
            <div className="rounded-lg border border-amber-500/45 bg-amber-950/65 p-2 text-[11px] text-amber-200">
              {activeJob.warning ||
                "CPU DEV MOCK OUTPUT: Generated without an NVIDIA CUDA GPU."}
            </div>
          )}

          {activeJob.error_message && (
            <div className="rounded-lg border border-rose-500/45 bg-rose-950/70 p-2 text-[11px] text-rose-200">
              {activeJob.error_code}: {activeJob.error_message}
            </div>
          )}

          {!isTerminalJobStatus(activeJob.status) && (
            <button
              type="button"
              disabled={cancelMutation.isPending}
              onClick={() => cancelMutation.mutate(activeJob.id)}
              className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg border border-rose-500/45 bg-rose-950/50 py-1 text-[11px] text-rose-200 transition-colors hover:bg-rose-900/50"
            >
              <XCircle className="h-3.5 w-3.5" />
              Cancel Reconstruction Job
            </button>
          )}

          {activeJob.status === "succeeded" && assetsQuery.data && (
            <div className="space-y-1.5 border-t border-white/10 pt-2">
              <div className="text-[11px] font-medium text-slate-200">
                3DGS Output Artifacts ({assetsQuery.data.visibility})
              </div>
              {assetsQuery.data.assets.map((asset) => (
                <div
                  key={asset.id}
                  className="flex items-center justify-between gap-2 rounded-lg border border-white/10 bg-slate-950/65 px-2.5 py-1.5 text-[11px]"
                >
                  <a
                    href={asset.download_url}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex flex-1 items-center gap-1.5 text-cyan-300 hover:text-cyan-200 hover:underline tabular-nums"
                  >
                    <Download className="h-3 w-3 shrink-0" />
                    .{asset.artifact_type} (
                    {asset.gaussian_count
                      ? `${asset.gaussian_count.toLocaleString()} splats`
                      : `${Math.round(asset.size_bytes / 1024)} KB`}
                    )
                  </a>
                  {asset.artifact_type === "splat" ? (
                    <button
                      type="button"
                      onClick={() =>
                        void handleLoadSplatPreview(
                          asset.download_url,
                          activeJob.name,
                          activeJob.is_mock
                        )
                      }
                      className="btn-spatial-primary inline-flex items-center gap-1 px-2 py-0.5 text-[10px]"
                    >
                      <Orbit className="h-3 w-3" />
                      Orbit Preview
                    </button>
                  ) : (
                    <span className="text-[10px] text-slate-400">
                      {asset.delivery_mode}
                    </span>
                  )}
                </div>
              ))}
              {previewErr && (
                <div className="text-[10px] text-rose-300">{previewErr}</div>
              )}
            </div>
          )}
        </div>
      )}

      <SplatPreviewCanvas
        points={loadedCloud?.points}
        sourceLabel={loadedCloud?.label ?? "Sample Corridor Cloud (Demo)"}
        isMock={loadedCloud?.isMock ?? true}
      />

      {jobs.length > 0 && (
        <div className="space-y-1.5">
          <div className="px-0.5 text-[11px] font-medium text-slate-400 tabular-nums">
            Recent Jobs ({jobs.length})
          </div>
          {jobs.map((j) => (
            <button
              key={j.id}
              type="button"
              onClick={() => setSelectedJobId(j.id)}
              className={`glass-card spatial-card-hover flex w-full items-center justify-between rounded-xl p-2 text-left text-[11px] ${
                j.id === activeJob?.id ? "!border-cyan-400/60 bg-cyan-950/35" : ""
              }`}
            >
              <span className="truncate font-medium text-slate-100">{j.name}</span>
              <span className="text-[10px] text-slate-400 tabular-nums">
                {j.status} · {j.progress_percent}%
              </span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
