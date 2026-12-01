import React from "react";
import { AlertTriangle, FolderOpen } from "lucide-react";
import type { VolumeResponse } from "../types/api";

interface VolumeBannerProps {
  volume: VolumeResponse;
  busy: boolean;
  onChangeVolume: () => void;
}

export const VolumeBanner: React.FC<VolumeBannerProps> = ({ volume, busy, onChangeVolume }) => {
  const { metadata } = volume;

  return (
    <>
      <div className="volume-banner">
        <div className="meta-pills">
          <div className="meta-item">
            <span className="meta-label">Case</span>
            <span className="meta-value">{volume.case_id}</span>
          </div>
          <div className="meta-item">
            <span className="meta-label">Dimensions</span>
            <span className="meta-value">{metadata.size_xyz.join(" × ")}</span>
          </div>
          <div className="meta-item">
            <span className="meta-label">Spacing (mm)</span>
            <span className="meta-value">
              {metadata.spacing_xyz.map((v) => v.toFixed(3)).join(" × ")}
            </span>
          </div>
          <div className="meta-item">
            <span className="meta-label">Orientation</span>
            <span className="meta-value">
              {metadata.orientation} → {metadata.model_orientation}
            </span>
          </div>
          <div className="meta-item">
            <span className="meta-label">Intensity (p01–p99)</span>
            <span className="meta-value">
              {Math.round(metadata.intensity_p01)} to {Math.round(metadata.intensity_p99)}
            </span>
          </div>
          <div className="meta-item">
            <span className="meta-label">Format</span>
            <span className="meta-value">{metadata.source_format}</span>
          </div>
        </div>

        <button
          type="button"
          className="btn-apple-secondary"
          disabled={busy}
          onClick={onChangeVolume}
        >
          <FolderOpen size={14} />
          Change Volume
        </button>
      </div>

      {volume.warnings.map((warning, idx) => (
        <div key={idx} className="warning-banner">
          <AlertTriangle size={15} style={{ flexShrink: 0 }} />
          <span>{warning}</span>
        </div>
      ))}
    </>
  );
};
