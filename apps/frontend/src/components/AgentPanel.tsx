"use client";

import { useState, type FormEvent } from "react";
import { useAgentChatMutation, useConfirmActionMutation } from "@/hooks/use-agent";
import {
  WRITE_TOOL_LABELS,
  citationLabel,
  isConfirmationExpired,
  summarizeConfirmation,
  validateConfirmationFile,
} from "@/lib/agent-utils";
import { useAgentStore, type AgentMessage, type TrackedConfirmation } from "@/store/agent-store";
import { useAuthStore } from "@/store/auth-store";

function ConfirmationCard({ tracked }: { tracked: TrackedConfirmation }) {
  const { confirmation: conf, status, detail } = tracked;
  const confirmMutation = useConfirmActionMutation();
  const [file, setFile] = useState<File | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);
  const expired = status === "expired" || isConfirmationExpired(conf);
  const done = status === "approved" || status === "rejected";
  const busy = status === "submitting";

  function approve() {
    if (conf.requires_file) {
      const err = validateConfirmationFile(file);
      if (err) {
        setFileError(err);
        return;
      }
    }
    setFileError(null);
    confirmMutation.mutate({
      actionId: conf.action_id,
      token: conf.confirmation_token,
      approve: true,
      file,
    });
  }

  return (
    <div
      data-testid="confirmation-card"
      className="space-y-2 rounded border border-amber-600/70 bg-amber-950/40 p-2.5"
    >
      <div className="flex items-center justify-between">
        <span className="font-semibold text-amber-200">Approval required</span>
        <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] uppercase text-amber-300">
          {done ? status : expired ? "expired" : "pending"}
        </span>
      </div>
      <div className="text-[11px] text-slate-200">{WRITE_TOOL_LABELS[conf.tool]}</div>
      <dl className="grid grid-cols-[auto_1fr] gap-x-2 gap-y-0.5 text-[11px]">
        {summarizeConfirmation(conf).map((row) => (
          <div key={row.label} className="contents">
            <dt className="text-slate-400">{row.label}</dt>
            <dd className="break-all text-slate-100">{row.value}</dd>
          </div>
        ))}
      </dl>

      {conf.requires_file && !done && !expired && (
        <div className="space-y-1">
          <input
            type="file"
            accept=".zip,application/zip"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            className="w-full text-[11px] text-slate-300 file:mr-2 file:rounded file:border-0 file:bg-slate-800 file:px-2 file:py-0.5 file:text-sky-300"
          />
          {fileError && <p className="text-[11px] text-red-300">{fileError}</p>}
        </div>
      )}

      {detail && !done && <p className="text-[11px] text-red-300">{detail}</p>}
      {status === "approved" && (
        <p className="text-[11px] text-emerald-300">Approved and executed by the gateway.</p>
      )}
      {status === "rejected" && <p className="text-[11px] text-slate-400">Rejected. Nothing ran.</p>}
      {expired && !done && (
        <p className="text-[11px] text-slate-400">
          This request expired. Ask the assistant again to create a new one.
        </p>
      )}

      {!done && !expired && (
        <div className="flex gap-2">
          <button
            type="button"
            disabled={busy}
            onClick={approve}
            className="flex-1 rounded bg-emerald-600 py-1 text-[11px] font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
          >
            {busy ? "Working…" : "Approve"}
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() =>
              confirmMutation.mutate({
                actionId: conf.action_id,
                token: conf.confirmation_token,
                approve: false,
              })
            }
            className="flex-1 rounded border border-rose-700/70 bg-rose-950/50 py-1 text-[11px] text-rose-200 hover:bg-rose-900/50 disabled:opacity-50"
          >
            Reject
          </button>
        </div>
      )}
    </div>
  );
}

function MessageBubble({ message }: { message: AgentMessage }) {
  const expandedKey = useAgentStore((s) => s.expandedCitationKey);
  const toggleCitation = useAgentStore((s) => s.toggleCitation);
  const tracked = useAgentStore((s) =>
    message.confirmationId ? s.confirmations[message.confirmationId] : undefined
  );
  const isUser = message.role === "user";

  return (
    <div className={`flex ${isUser ? "justify-end" : "justify-start"}`}>
      <div
        className={`max-w-[92%] space-y-2 rounded px-2.5 py-2 text-[11px] ${
          isUser
            ? "bg-sky-700 text-white"
            : message.isError
              ? "border border-red-800 bg-red-950/60 text-red-200"
              : message.blocked
                ? "border border-amber-700 bg-amber-950/50 text-amber-200"
                : "border border-slate-800 bg-slate-950 text-slate-200"
        }`}
      >
        <p className="whitespace-pre-wrap break-words">{message.text}</p>

        {message.citations.length > 0 && (
          <div className="space-y-1 border-t border-slate-800 pt-1.5">
            <div className="text-[10px] uppercase tracking-wide text-slate-400">Sources</div>
            {message.citations.map((c) => {
              const key = `${message.id}:${c.chunk_id}`;
              const open = expandedKey === key;
              return (
                <div key={c.chunk_id}>
                  <button
                    type="button"
                    aria-expanded={open}
                    onClick={() => toggleCitation(message.id, c.chunk_id)}
                    className="w-full truncate rounded border border-slate-800 bg-slate-900 px-2 py-1 text-left text-sky-300 hover:border-sky-600"
                  >
                    {citationLabel(c)}
                  </button>
                  {open && (
                    <div className="mt-1 space-y-1 rounded border border-slate-800 bg-slate-900 p-2 text-[10px] text-slate-300">
                      <p className="whitespace-pre-wrap">{c.snippet}</p>
                      <p className="text-slate-500">
                        chunk {c.chunk_id} · relevance {c.score} · doc sha256{" "}
                        {c.doc_sha256.slice(0, 12)}
                      </p>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}

        {tracked && <ConfirmationCard tracked={tracked} />}
      </div>
    </div>
  );
}

export function AgentPanel() {
  const user = useAuthStore((s) => s.user);
  const messages = useAgentStore((s) => s.messages);
  const reset = useAgentStore((s) => s.reset);
  const chat = useAgentChatMutation();
  const [draft, setDraft] = useState("");

  if (!user) {
    return (
      <div className="rounded border border-slate-800 bg-slate-950 p-3 text-slate-400">
        Sign in to ask the AI assistant about places, routes, 3D jobs, and platform docs.
      </div>
    );
  }

  function submit(ev: FormEvent) {
    ev.preventDefault();
    const text = draft.trim();
    if (!text || chat.isPending) return;
    setDraft("");
    chat.mutate(text);
  }

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between">
        <h3 className="font-semibold text-slate-200">AI Assistant</h3>
        {messages.length > 0 && (
          <button
            type="button"
            onClick={reset}
            className="text-[10px] text-slate-400 hover:text-slate-200"
          >
            Clear
          </button>
        )}
      </div>
      <p className="text-[11px] text-slate-400">
        Ask in plain language. Answers from docs include sources. Anything that changes data needs
        your explicit approval, and runs with your own permissions.
      </p>

      <div className="space-y-2" aria-live="polite">
        {messages.map((m) => (
          <MessageBubble key={m.id} message={m} />
        ))}
        {chat.isPending && <div className="text-[11px] text-slate-400">Thinking…</div>}
      </div>

      <form onSubmit={submit} className="flex gap-2">
        <input
          value={draft}
          maxLength={4000}
          onChange={(e) => setDraft(e.target.value)}
          placeholder="e.g. How does smart routing fall back?"
          className="min-w-0 flex-1 rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5"
        />
        <button
          type="submit"
          disabled={chat.isPending || !draft.trim()}
          className="rounded bg-sky-600 px-3 font-medium text-white hover:bg-sky-500 disabled:opacity-50"
        >
          Send
        </button>
      </form>
    </div>
  );
}
