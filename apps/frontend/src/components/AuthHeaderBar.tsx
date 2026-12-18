"use client";

import { Globe2, LogIn, LogOut, ShieldCheck, X } from "lucide-react";
import { useState, type FormEvent } from "react";
import { createPortal } from "react-dom";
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

  const isReady = readinessStatus === "ready";

  return (
    <header className="glass-hud flex items-center justify-between rounded-2xl px-4 py-2">
      <div className="flex items-center gap-3">
        <div className="flex items-center gap-2">
          <div className="flex h-7 w-7 items-center justify-center rounded-lg border border-cyan-400/40 bg-gradient-to-br from-cyan-500/25 to-indigo-500/25 shadow-[0_0_16px_-4px_rgba(34,211,238,0.65)]">
            <Globe2 className="h-4 w-4 text-cyan-300" />
          </div>
          <span className="text-sm font-semibold tracking-tight text-slate-50">
            Geospatial Mapping, 3DGS, CV &amp; Copilot
          </span>
        </div>

        <span
          className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${
            isReady
              ? "border-emerald-500/40 bg-emerald-950/70 text-emerald-300"
              : "border-amber-500/40 bg-amber-950/70 text-amber-300"
          }`}
        >
          <span
            className={`h-1.5 w-1.5 rounded-full ${
              isReady ? "bg-emerald-400 shadow-[0_0_8px_#34d399]" : "bg-amber-400"
            }`}
          />
          Gateway: {readinessStatus ?? "checking"}
        </span>

        <span
          title="Live GPU / OSRM / OpenAI-compat services auto-report honest mock or simulated badges when offline."
          className="hidden sm:inline-flex items-center gap-1 rounded-full border border-white/10 bg-white/5 px-2.5 py-0.5 text-[10px] font-medium text-slate-300"
        >
          <ShieldCheck className="h-3 w-3 text-cyan-300" />
          Honest Mode Badges Active
        </span>
      </div>

      <div className="flex items-center gap-2.5">
        {user ? (
          <>
            <span className="text-xs text-slate-200">
              {user.full_name}{" "}
              <span className="ml-1 rounded-md border border-cyan-400/25 bg-cyan-500/10 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-cyan-300">
                {user.role}
              </span>
            </span>
            <button
              type="button"
              onClick={() => void handleLogout()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-white/5 px-2.5 py-1 text-xs font-medium text-slate-200 transition-colors hover:border-white/20 hover:bg-white/10"
            >
              <LogOut className="h-3.5 w-3.5 text-slate-400" />
              Sign out
            </button>
          </>
        ) : (
          <button
            type="button"
            onClick={() => setModalOpen(true)}
            className="btn-spatial-primary inline-flex items-center gap-1.5 px-3 py-1.5 text-xs"
          >
            <LogIn className="h-3.5 w-3.5" />
            Sign in / Register
          </button>
        )}
      </div>

      {modalOpen &&
        typeof document !== "undefined" &&
        createPortal(
          <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/75 p-4 backdrop-blur-md">
            <div className="glass-hud w-full max-w-sm rounded-2xl p-5">
              <div className="mb-4 flex items-center justify-between">
                <h2 className="text-sm font-semibold tracking-tight text-slate-50">
                  {mode === "login" ? "Sign in" : "Create account"}
                </h2>
                <button
                  type="button"
                  onClick={() => setModalOpen(false)}
                  className="rounded-lg p-1 text-slate-400 transition-colors hover:bg-white/10 hover:text-slate-100"
                  aria-label="Close"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>

              {errorMsg && (
                <p className="mb-3 rounded-lg border border-rose-500/40 bg-rose-950/60 p-2 text-xs text-rose-200">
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
                      className="glass-input mt-1 w-full text-xs"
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
                    className="glass-input mt-1 w-full text-xs"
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
                    className="glass-input mt-1 w-full text-xs"
                  />
                </div>

                <button
                  type="submit"
                  disabled={submitting}
                  className="btn-spatial-primary w-full py-2 text-xs"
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
                  className="text-xs text-cyan-400 hover:text-cyan-300 hover:underline"
                >
                  {mode === "login"
                    ? "Need an account? Register"
                    : "Already registered? Sign in"}
                </button>
              </div>
            </div>
          </div>,
          document.body
        )}
    </header>
  );
}
