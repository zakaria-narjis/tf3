import React from "react";
import { CheckCircle2, Circle, Loader2, XCircle } from "lucide-react";
import type { PhaseState } from "../types/api";

interface PhaseBarProps {
  phases: PhaseState[];
}

export const PhaseBar: React.FC<PhaseBarProps> = ({ phases }) => {
  if (!phases.length) return null;

  return (
    <section className="phase-bar-container" aria-label="Segmentation phases">
      <div className="phase-grid">
        {phases.map((phase, idx) => {
          const isCompleted = phase.status === "completed";
          const isRunning = phase.status === "running";
          const isFailed = phase.status === "failed";

          return (
            <div
              key={phase.id}
              className={`phase-rect ${phase.status}`}
              title={phase.detail || phase.description}
            >
              <div className="phase-top">
                <div className="phase-step-badge">
                  {isCompleted ? (
                    <CheckCircle2 size={15} color="#1a7f37" strokeWidth={2.3} />
                  ) : isRunning ? (
                    <Loader2 size={15} color="#0071e3" className="spin" strokeWidth={2.3} />
                  ) : isFailed ? (
                    <XCircle size={15} color="#ff3b30" strokeWidth={2.3} />
                  ) : (
                    <Circle size={14} color="#a1a1a6" strokeWidth={2} />
                  )}
                  <span>
                    {idx + 1}. {phase.label}
                  </span>
                </div>
                {phase.duration_seconds !== null && phase.duration_seconds !== undefined ? (
                  <span className="phase-duration">{phase.duration_seconds.toFixed(1)}s</span>
                ) : null}
              </div>
              <div className="phase-detail">
                {phase.detail ||
                  (isCompleted
                    ? "Completed"
                    : isRunning
                    ? "In progress…"
                    : isFailed
                    ? "Failed"
                    : phase.description)}
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
};
