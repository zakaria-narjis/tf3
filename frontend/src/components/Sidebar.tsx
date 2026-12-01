import React from "react";
import { Cpu, PanelLeftClose, Scan } from "lucide-react";
import type { HealthResponse, TaskDefinition } from "../types/api";

interface SidebarProps {
  collapsed: boolean;
  onToggleCollapse: () => void;
  tasks: TaskDefinition[];
  selectedTaskId: string;
  onSelectTask: (taskId: string) => void;
  health: HealthResponse | null;
}

export const Sidebar: React.FC<SidebarProps> = ({
  collapsed,
  onToggleCollapse,
  tasks,
  selectedTaskId,
  onSelectTask,
  health,
}) => {
  const worker = health?.worker;
  const workerReady = Boolean(worker?.online && worker?.cuda_available && worker?.model_ready);
  const dotClass = workerReady ? "green" : worker?.online ? "amber" : "red";

  return (
    <aside className={`sidebar ${collapsed ? "collapsed" : ""}`} aria-label="Segmentation tasks">
      <div className="sidebar-header">
        <div className="brand-group">
          <div className="brand-mark" aria-hidden="true">
            <Scan size={16} strokeWidth={2.2} />
          </div>
          <div>
            <div className="brand-title">ToothFairy Studio</div>
            <div className="brand-subtitle">3D Medical AI</div>
          </div>
        </div>
        <button
          type="button"
          className="icon-btn"
          onClick={onToggleCollapse}
          title="Hide sidebar"
          aria-label="Hide sidebar"
        >
          <PanelLeftClose size={18} />
        </button>
      </div>

      <div className="sidebar-section-label">Segmentation Tasks</div>

      <nav className="task-list">
        {tasks.map((task) => {
          const active = task.id === selectedTaskId;
          return (
            <button
              key={task.id}
              type="button"
              className={`task-item ${active ? "active" : ""}`}
              onClick={() => onSelectTask(task.id)}
            >
              <div className="task-icon" aria-hidden="true">
                <svg
                  width="18"
                  height="18"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.9"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                >
                  <path d="M7 3.5C4.8 3.5 3.5 5.4 3.5 7.9c0 2.5.9 4.5 1.8 6.8.7 1.8 1.2 4.3 2 5.4.5.7 1.4.7 1.9-.1.7-1.1 1-3 1.7-3.8.6-.7 1.6-.7 2.2 0 .7.8 1 2.7 1.7 3.8.5.8 1.4.8 1.9.1.8-1.1 1.3-3.6 2-5.4.9-2.3 1.8-4.3 1.8-6.8 0-2.5-1.3-4.4-3.5-4.4-1.7 0-3 .9-4 1.3-.6.2-1.4.2-2 0-1-.4-2.3-1.3-4-1.3Z" />
                </svg>
              </div>
              <div className="task-meta">
                <span className="task-name">{task.name}</span>
                <span className="task-sub">{task.subtitle}</span>
              </div>
            </button>
          );
        })}
      </nav>

      <div className="sidebar-footer">
        <div className="status-card">
          <div className="status-row">
            <span style={{ display: "inline-flex", alignItems: "center", gap: 7, fontWeight: 600 }}>
              <span className={`status-dot ${dotClass}`} />
              GPU Worker
            </span>
            <span style={{ color: "var(--apple-ink-secondary)", fontSize: 11.5 }}>
              {workerReady ? "Ready" : worker?.online ? "Limited" : "Offline"}
            </span>
          </div>
          <div className="status-row" style={{ color: "var(--apple-ink-secondary)", fontSize: 11.5 }}>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 5, minWidth: 0 }}>
              <Cpu size={13} />
              <span style={{ whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                {worker?.gpu_name || "Waiting for worker…"}
              </span>
            </span>
            {worker?.vram_gib ? (
              <span style={{ fontFamily: "var(--font-mono)", fontSize: 11, flexShrink: 0 }}>
                {worker.vram_gib.toFixed(1)} GiB
              </span>
            ) : null}
          </div>
          {worker?.error ? (
            <div style={{ fontSize: 11, color: "var(--apple-red)", lineHeight: 1.35 }}>
              {worker.error}
            </div>
          ) : null}
        </div>
      </div>
    </aside>
  );
};
