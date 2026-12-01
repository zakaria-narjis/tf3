import React, { useMemo, useState } from "react";
import { Box, ChevronDown, ChevronRight, Download, FileSpreadsheet, Film, Layers } from "lucide-react";
import { downloadArtifactUrl } from "../api/client";
import type { JobResponse } from "../types/api";

interface ResultsPanelProps {
  job: JobResponse;
  onInspectIn3D: (label: number) => void;
}

export const ResultsPanel: React.FC<ResultsPanelProps> = ({ job, onInspectIn3D }) => {
  const [query, setQuery] = useState("");
  const [showRunDetails, setShowRunDetails] = useState(false);

  const filteredLabels = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return job.labels;
    return job.labels.filter(
      (item) =>
        item.name.toLowerCase().includes(q) ||
        item.group.toLowerCase().includes(q) ||
        String(item.value) === q
    );
  }, [job.labels, query]);

  return (
    <div className="results-container">
      {/* Export Downloads */}
      <div className="download-grid">
        <a className="download-card" href={downloadArtifactUrl(job.job_id, "mask")} download>
          <div style={{ display: "flex", alignItems: "center", gap: 11 }}>
            <Layers size={20} color="#0071e3" />
            <div>
              <div style={{ fontWeight: 600, fontSize: 13.5 }}>Segmentation Mask</div>
              <div style={{ fontSize: 12, color: "var(--apple-ink-secondary)" }}>
                Original geometry · .nii.gz
              </div>
            </div>
          </div>
          <Download size={16} color="#6e6e73" />
        </a>

        {job.has_video ? (
          <a className="download-card" href={downloadArtifactUrl(job.job_id, "video")} download>
            <div style={{ display: "flex", alignItems: "center", gap: 11 }}>
              <Film size={20} color="#0071e3" />
              <div>
                <div style={{ fontWeight: 600, fontSize: 13.5 }}>3D Turntable Render</div>
                <div style={{ fontSize: 12, color: "var(--apple-ink-secondary)" }}>
                  H.264 360° preview · .mp4
                </div>
              </div>
            </div>
            <Download size={16} color="#6e6e73" />
          </a>
        ) : null}

        <a className="download-card" href={downloadArtifactUrl(job.job_id, "legend")} download>
          <div style={{ display: "flex", alignItems: "center", gap: 11 }}>
            <FileSpreadsheet size={20} color="#0071e3" />
            <div>
              <div style={{ fontWeight: 600, fontSize: 13.5 }}>Label Legend & Volumes</div>
              <div style={{ fontSize: 12, color: "var(--apple-ink-secondary)" }}>
                Structured table · .csv
              </div>
            </div>
          </div>
          <Download size={16} color="#6e6e73" />
        </a>
      </div>

      {/* Detected Structures Table */}
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
        <div>
          <strong style={{ fontSize: 15 }}>Detected Anatomical Structures</strong>
          <span style={{ marginLeft: 8, fontSize: 12.5, color: "var(--apple-ink-secondary)" }}>
            {job.labels.length} of 77 classes present
          </span>
        </div>
        <input
          type="text"
          className="apple-input"
          placeholder="Search structures…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          style={{ width: 240 }}
        />
      </div>

      <div className="structures-table-wrap">
        <table className="structures-table">
          <thead>
            <tr>
              <th>Label</th>
              <th>Structure</th>
              <th>Group</th>
              <th>Voxels</th>
              <th>Volume (mm³)</th>
              <th style={{ textAlign: "right" }}>Action</th>
            </tr>
          </thead>
          <tbody>
            {filteredLabels.map((item) => (
              <tr key={item.value}>
                <td style={{ fontFamily: "var(--font-mono)" }}>{item.value}</td>
                <td>
                  <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
                    <span
                      className="color-swatch"
                      style={{ background: item.color, borderColor: "rgba(0,0,0,0.16)" }}
                    />
                    <span style={{ fontWeight: 500 }}>{item.name}</span>
                  </span>
                </td>
                <td style={{ color: "var(--apple-ink-secondary)" }}>{item.group}</td>
                <td style={{ fontFamily: "var(--font-mono)" }}>{item.voxels.toLocaleString()}</td>
                <td style={{ fontFamily: "var(--font-mono)" }}>{item.volume_mm3.toFixed(2)}</td>
                <td style={{ textAlign: "right" }}>
                  {job.has_surfaces ? (
                    <button
                      type="button"
                      className="btn-apple-secondary"
                      style={{ padding: "4px 10px", fontSize: 12 }}
                      onClick={() => onInspectIn3D(item.value)}
                    >
                      <Box size={12} />
                      Inspect 3D
                    </button>
                  ) : null}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Expandable Run Details */}
      {job.run_details ? (
        <div
          style={{
            border: "1px solid var(--apple-border)",
            borderRadius: 14,
            background: "var(--apple-bg)",
            overflow: "hidden",
          }}
        >
          <button
            type="button"
            onClick={() => setShowRunDetails((v) => !v)}
            style={{
              width: "100%",
              padding: "11px 14px",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              border: "none",
              background: "transparent",
              cursor: "pointer",
              fontWeight: 600,
              fontSize: 13,
              color: "var(--apple-ink)",
            }}
          >
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              {showRunDetails ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
              Inference Telemetry & Run Details
            </span>
            <span style={{ fontFamily: "var(--font-mono)", fontSize: 11.5, color: "var(--apple-ink-secondary)" }}>
              Peak VRAM: {job.run_details.peak_vram_mib.toFixed(1)} MiB · Batch {job.run_details.patch_batch_size}
            </span>
          </button>
          {showRunDetails ? (
            <pre
              style={{
                margin: 0,
                padding: "12px 14px",
                borderTop: "1px solid var(--apple-border)",
                background: "#ffffff",
                fontFamily: "var(--font-mono)",
                fontSize: 12,
                overflowX: "auto",
              }}
            >
              {JSON.stringify(job.run_details, null, 2)}
            </pre>
          ) : null}
        </div>
      ) : null}
    </div>
  );
};
