"use client";

import { useState, type FormEvent } from "react";
import { apiFetch, ApiRequestError } from "@/lib/api-client";
import { useAuthStore } from "@/store/auth-store";
import type { TokenPairResponse } from "@/types/api";

export function AuthHeaderBar({ readinessStatus }: { readinessStatus?: string }) {
  const user = useAuthStore((s) => s.user);
  const clearSession = useAuthStore((s) => s.clearSession);
  const setSession = useAuthStore((s) => s.setSession);
  const refreshToken = useAuthStore((s) => s.refreshToken);

  const [modalOpen, setModalOpen] = useState(false);
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [fullName, setFullName] = useState("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  async function handleSubmit(ev: FormEvent) {
    ev.preventDefault();
    setErrorMsg(null);
    setSubmitting(true);
    try {
      const path = mode === "login" ? "/api/v1/auth/login" : "/api/v1/auth/register";
      const body =
        mode === "login"
          ? { email, password }
          : { email, password, full_name: fullName };
      const resp = await apiFetch<TokenPairResponse>(
        path,
        { method: "POST", body: JSON.stringify(body) },
        false
      );
      setSession({
        user: resp.user,
        accessToken: resp.access_token,
        refreshToken: resp.refresh_token,
      });
      setModalOpen(false);
      setPassword("");
    } catch (err) {
      setErrorMsg(err instanceof ApiRequestError ? err.message : "Authentication failed.");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleLogout() {
    try {
      await apiFetch<void>(
        "/api/v1/auth/logout",
        {
          method: "POST",
          body: refreshToken ? JSON.stringify({ refresh_token: refreshToken }) : undefined,
        },
        false
      );
    } catch {
      // Clear local session regardless of upstream availability
    } finally {
      clearSession();
    }
  }

  return (
    <header className="flex items-center justify-between border-b border-slate-800 bg-slate-900 px-4 py-2.5">
      <div className="flex items-center gap-3">
        <span className="text-sm font-semibold tracking-tight text-slate-100">
          Geospatial Mapping, 3DGS, CV &amp; Copilot
        </span>
        <span
          className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
            readinessStatus === "ready"
              ? "bg-emerald-950 text-emerald-300 border border-emerald-700/60"
              : "bg-amber-950 text-amber-300 border border-amber-700/60"
          }`}
        >
          Gateway: {readinessStatus ?? "checking"}
        </span>
        <span
          title="Live GPU / OSRM / OpenAI-compat services auto-report honest mock or simulated badges when offline."
          className="hidden sm:inline-block rounded-full border border-slate-700 bg-slate-800/80 px-2 py-0.5 text-[10px] text-slate-300"
        >
          Honest Mode Badges Active
        </span>
      </div>

      <div className="flex items-center gap-3">
        {user ? (
          <>
            <span className="text-xs text-slate-300">
              {user.full_name}{" "}
              <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] uppercase text-sky-300">
                {user.role}
              </span>
            </span>
            <button
              type="button"
              onClick={() => void handleLogout()}
              className="rounded border border-slate-700 px-2.5 py-1 text-xs text-slate-200 hover:bg-slate-800"
            >
              Sign out
            </button>
          </>
        ) : (
          <button
            type="button"
            onClick={() => setModalOpen(true)}
            className="rounded bg-sky-600 px-3 py-1 text-xs font-medium text-white hover:bg-sky-500"
          >
            Sign in / Register
          </button>
        )}
      </div>

      {modalOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
          <div className="w-full max-w-sm rounded-lg border border-slate-800 bg-slate-900 p-5 shadow-xl">
            <div className="mb-4 flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-100">
                {mode === "login" ? "Sign in" : "Create account"}
              </h2>
              <button
                type="button"
                onClick={() => setModalOpen(false)}
                className="text-xs text-slate-400 hover:text-slate-200"
              >
                Close
              </button>
            </div>

            {errorMsg && (
              <p className="mb-3 rounded border border-red-800 bg-red-950/60 p-2 text-xs text-red-200">
                {errorMsg}
              </p>
            )}

            <form onSubmit={(e) => void handleSubmit(e)} className="space-y-3">
              {mode === "register" && (
                <div>
                  <label className="block text-xs text-slate-400">Full Name</label>
                  <input
                    required
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                    className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100"
                  />
                </div>
              )}
              <div>
                <label className="block text-xs text-slate-400">Email</label>
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100"
                />
              </div>
              <div>
                <label className="block text-xs text-slate-400">Password (min 8 chars)</label>
                <input
                  type="password"
                  required
                  minLength={8}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100"
                />
              </div>

              <button
                type="submit"
                disabled={submitting}
                className="w-full rounded bg-sky-600 py-1.5 text-xs font-medium text-white hover:bg-sky-500 disabled:opacity-50"
              >
                {submitting
                  ? "Submitting..."
                  : mode === "login"
                    ? "Sign in"
                    : "Register"}
              </button>
            </form>

            <div className="mt-3 text-center">
              <button
                type="button"
                onClick={() => {
                  setMode(mode === "login" ? "register" : "login");
                  setErrorMsg(null);
                }}
                className="text-xs text-sky-400 hover:underline"
              >
                {mode === "login"
                  ? "Need an account? Register"
                  : "Already registered? Sign in"}
              </button>
            </div>
          </div>
        </div>
      )}
    </header>
  );
}
