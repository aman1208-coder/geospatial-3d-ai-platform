"use client";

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
        <div className="rounded border border-slate-800 bg-slate-950 p-3 text-slate-400">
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
        className="space-y-2.5 rounded border border-slate-800 bg-slate-950 p-3"
      >
        <h3 className="font-semibold text-slate-200">
          New 3D Gaussian Splatting Job
        </h3>
        <p className="text-[11px] text-slate-400">
          Upload a .zip of JPEG/PNG/WebP images (+ optional COLMAP poses). Engine: Nerfstudio{" "}
          <code>splatfacto</code> (Apache-2.0).
        </p>

        {formError && (
          <p className="rounded border border-red-800 bg-red-950/60 p-2 text-red-200">
            {formError}
          </p>
        )}

        <input
          required
          placeholder="Scene name (e.g., Campus North Survey)"
          value={sceneName}
          onChange={(e) => setSceneName(e.target.value)}
          className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5"
        />

        <select
          value={canPublishPublicFeatures(user) ? visibility : "private"}
          disabled={!canPublishPublicFeatures(user)}
          onChange={(e) => setVisibility(e.target.value as FeatureVisibility)}
          className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1.5 disabled:opacity-60"
        >
          <option value="private">Private (5-min presigned URLs only)</option>
          <option value="public">Public CDN-cacheable (editor/admin)</option>
        </select>

        <input
          type="file"
          accept=".zip,application/zip"
          onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
          className="w-full text-[11px] text-slate-300 file:mr-2 file:rounded file:border-0 file:bg-slate-800 file:px-2.5 file:py-1 file:text-xs file:text-sky-300"
        />

        <button
          type="submit"
          disabled={createMutation.isPending}
          className="w-full rounded bg-sky-600 py-1.5 font-medium text-white hover:bg-sky-500 disabled:opacity-50"
        >
          {createMutation.isPending ? "Validating & Queueing..." : "Queue 3DGS Reconstruction"}
        </button>
      </form>

      {activeJob && (
        <div className="space-y-2 rounded border border-slate-800 bg-slate-950 p-3">
          <div className="flex items-center justify-between">
            <span className="font-semibold text-slate-100">{activeJob.name}</span>
            <span className="rounded bg-slate-800 px-2 py-0.5 text-[10px] uppercase text-sky-300">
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

          <div className="h-2 w-full overflow-hidden rounded bg-slate-800">
            <div
              className="h-full bg-sky-500 transition-all"
              style={{ width: `${activeJob.progress_percent}%` }}
            />
          </div>
          <div className="flex items-center justify-between text-[11px] text-slate-400">
            <span>Stage: {activeJob.stage}</span>
            <span>{activeJob.progress_percent}%</span>
          </div>

          <div className="text-[10px] text-slate-400">
            Engine: {activeJob.pipeline_engine} ({activeJob.pipeline_version}) · Images:{" "}
            {activeJob.image_count}
          </div>

          {activeJob.is_mock && (
            <div className="rounded border border-amber-600/80 bg-amber-950/80 p-2 text-[11px] text-amber-200">
              {activeJob.warning ||
                "CPU DEV MOCK OUTPUT: Generated without an NVIDIA CUDA GPU."}
            </div>
          )}

          {activeJob.error_message && (
            <div className="rounded border border-red-800 bg-red-950/70 p-2 text-[11px] text-red-200">
              {activeJob.error_code}: {activeJob.error_message}
            </div>
          )}

          {!isTerminalJobStatus(activeJob.status) && (
            <button
              type="button"
              disabled={cancelMutation.isPending}
              onClick={() => cancelMutation.mutate(activeJob.id)}
              className="w-full rounded border border-rose-700/70 bg-rose-950/50 py-1 text-[11px] text-rose-200 hover:bg-rose-900/50"
            >
              Cancel Reconstruction Job
            </button>
          )}

          {activeJob.status === "succeeded" && assetsQuery.data && (
            <div className="space-y-1.5 border-t border-slate-800 pt-2">
              <div className="text-[11px] font-medium text-slate-200">
                3DGS Output Artifacts ({assetsQuery.data.visibility})
              </div>
              {assetsQuery.data.assets.map((asset) => (
                <div
                  key={asset.id}
                  className="flex items-center justify-between gap-2 rounded border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-[11px]"
                >
                  <a
                    href={asset.download_url}
                    target="_blank"
                    rel="noreferrer"
                    className="flex-1 text-sky-300 hover:underline"
                  >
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
                      className="rounded bg-sky-600 px-2 py-0.5 text-[10px] font-medium text-white hover:bg-sky-500"
                    >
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
          <div className="text-[11px] font-medium text-slate-400">
            Recent Jobs ({jobs.length})
          </div>
          {jobs.map((j) => (
            <button
              key={j.id}
              type="button"
              onClick={() => setSelectedJobId(j.id)}
              className={`flex w-full items-center justify-between rounded border p-2 text-left text-[11px] ${
                j.id === activeJob?.id
                  ? "border-sky-500 bg-slate-800/70"
                  : "border-slate-800 bg-slate-950"
              }`}
            >
              <span className="truncate font-medium text-slate-200">{j.name}</span>
              <span className="text-[10px] text-slate-400">
                {j.status} · {j.progress_percent}%
              </span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
