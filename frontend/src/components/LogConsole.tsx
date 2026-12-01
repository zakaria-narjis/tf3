import React, { useEffect, useRef, useState } from "react";
import { ChevronDown, ChevronUp, Copy, Maximize2, Terminal, Trash2 } from "lucide-react";
import type { LogEntry } from "../types/api";

interface LogConsoleProps {
  logs: LogEntry[];
  streaming: boolean;
  onClear: () => void;
}

type DrawerMode = "minimized" | "open" | "expanded";
type FilterMode = "all" | "phase" | "issues";

function formatTime(iso: string): string {
  try {
    const date = new Date(iso);
    return date.toLocaleTimeString([], {
      hour12: false,
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  } catch {
    return "--:--:--";
  }
}

export const LogConsole: React.FC<LogConsoleProps> = ({ logs, streaming, onClear }) => {
  const [mode, setMode] = useState<DrawerMode>("open");
  const [filter, setFilter] = useState<FilterMode>("all");
  const [copied, setCopied] = useState(false);
  const bodyRef = useRef<HTMLDivElement | null>(null);

  const filteredLogs = logs.filter((entry) => {
    if (filter === "phase") return entry.level === "phase" || entry.level === "done";
    if (filter === "issues") return entry.level === "warn" || entry.level === "error";
    return true;
  });

  useEffect(() => {
    if (mode !== "minimized" && bodyRef.current) {
      bodyRef.current.scrollTop = bodyRef.current.scrollHeight;
    }
  }, [filteredLogs.length, mode]);

  const latest = logs[logs.length - 1];

  const handleCopy = (e: React.MouseEvent) => {
    e.stopPropagation();
    const text = logs
      .map((l) => `[${formatTime(l.timestamp)}] [${l.level.toUpperCase()}] ${l.phase ? `(${l.phase}) ` : ""}${l.message}`)
      .join("\n");
    navigator.clipboard?.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <section className={`console-drawer ${mode}`} aria-label="Segmentation logs console">
      <div
        className="console-header"
        onClick={() => setMode((prev) => (prev === "minimized" ? "open" : "minimized"))}
      >
        <div className="console-header-left">
          <span className="console-title">
            <Terminal size={14} />
            Console Logs
            <span
              className={`status-dot ${streaming ? "green" : "amber"}`}
              style={{ width: 7, height: 7 }}
              title={streaming ? "Live streaming" : "Idle"}
            />
          </span>
          {latest ? (
            <span className="console-preview">
              {formatTime(latest.timestamp)} · {latest.message}
            </span>
          ) : (
            <span className="console-preview">Ready for dental segmentation pipeline logs…</span>
          )}
        </div>

        <div className="console-actions" onClick={(e) => e.stopPropagation()}>
          {mode !== "minimized" ? (
            <>
              <button
                type="button"
                className={`console-pill ${filter === "all" ? "active" : ""}`}
                onClick={() => setFilter("all")}
              >
                All ({logs.length})
              </button>
              <button
                type="button"
                className={`console-pill ${filter === "phase" ? "active" : ""}`}
                onClick={() => setFilter("phase")}
              >
                Phases
              </button>
              <button
                type="button"
                className={`console-pill ${filter === "issues" ? "active" : ""}`}
                onClick={() => setFilter("issues")}
              >
                Warn/Err
              </button>
              <button type="button" className="icon-btn" title="Copy logs" onClick={handleCopy}>
                <Copy size={13} />
              </button>
              {copied ? (
                <span style={{ fontSize: 11, color: "var(--apple-green-deep)" }}>Copied</span>
              ) : null}
              <button
                type="button"
                className="icon-btn"
                title="Clear logs"
                onClick={onClear}
              >
                <Trash2 size={13} />
              </button>
              <button
                type="button"
                className="icon-btn"
                title={mode === "expanded" ? "Normal height" : "Expand console"}
                onClick={() => setMode(mode === "expanded" ? "open" : "expanded")}
              >
                <Maximize2 size={13} />
              </button>
            </>
          ) : null}
          <button
            type="button"
            className="icon-btn"
            title={mode === "minimized" ? "Expand console" : "Minimize console"}
            aria-label={mode === "minimized" ? "Expand console" : "Minimize console"}
            onClick={() => setMode((prev) => (prev === "minimized" ? "open" : "minimized"))}
          >
            {mode === "minimized" ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </button>
        </div>
      </div>

      {mode !== "minimized" ? (
        <div className="console-body" ref={bodyRef}>
          {filteredLogs.length === 0 ? (
            <div style={{ color: "#6b7280" }}>
              No log entries yet. Upload a CBCT scan and click &ldquo;Run Segmentation&rdquo; to
              stream live worker output.
            </div>
          ) : (
            filteredLogs.map((entry, idx) => (
              <div key={`${entry.timestamp}-${idx}`} className="log-line">
                <span className="log-ts">{formatTime(entry.timestamp)}</span>
                <span className={`log-badge ${entry.level}`}>{entry.level}</span>
                {entry.phase ? <span className="log-phase-tag">[{entry.phase}]</span> : null}
                <span className="log-msg">{entry.message}</span>
              </div>
            ))
          )}
        </div>
      ) : null}
    </section>
  );
};
