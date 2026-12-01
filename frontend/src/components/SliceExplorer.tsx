import React, { useEffect, useState } from "react";
import { sliceImageUrl } from "../api/client";
import type { Plane, VolumeResponse } from "../types/api";

interface SliceExplorerProps {
  volume: VolumeResponse;
  jobId: string | null;
}

type WindowPreset = "auto" | "dental_bone" | "soft_tissue" | "custom";

export const SliceExplorer: React.FC<SliceExplorerProps> = ({ volume, jobId }) => {
  const [nz, ny, nx] = volume.shape_zyx;
  const [z, setZ] = useState(() => Math.floor(nz / 2));
  const [y, setY] = useState(() => Math.floor(ny / 2));
  const [x, setX] = useState(() => Math.floor(nx / 2));

  const [preset, setPreset] = useState<WindowPreset>("auto");
  const [customCenter, setCustomCenter] = useState(() =>
    Math.round((volume.metadata.intensity_p01 + volume.metadata.intensity_p99) / 2)
  );
  const [customWidth, setCustomWidth] = useState(() =>
    Math.max(100, Math.round(volume.metadata.intensity_p99 - volume.metadata.intensity_p01))
  );
  const [opacity, setOpacity] = useState(0.55);
  const [showCrosshair, setShowCrosshair] = useState(true);

  useEffect(() => {
    setZ(Math.floor(volume.shape_zyx[0] / 2));
    setY(Math.floor(volume.shape_zyx[1] / 2));
    setX(Math.floor(volume.shape_zyx[2] / 2));
    setCustomCenter(
      Math.round((volume.metadata.intensity_p01 + volume.metadata.intensity_p99) / 2)
    );
    setCustomWidth(
      Math.max(100, Math.round(volume.metadata.intensity_p99 - volume.metadata.intensity_p01))
    );
  }, [volume.volume_id, volume.shape_zyx, volume.metadata.intensity_p01, volume.metadata.intensity_p99]);

  let windowLow = volume.metadata.intensity_p01;
  let windowHigh = volume.metadata.intensity_p99;
  if (preset === "dental_bone") {
    windowLow = -500;
    windowHigh = 3000;
  } else if (preset === "soft_tissue") {
    windowLow = -160;
    windowHigh = 240;
  } else if (preset === "custom") {
    windowLow = customCenter - customWidth / 2;
    windowHigh = customCenter + customWidth / 2;
  }

  const panes: Array<{
    plane: Plane;
    title: string;
    axisLabel: string;
    index: number;
    max: number;
    setIndex: (val: number) => void;
    directions: string;
    crosshairRowPct: number;
    crosshairColPct: number;
    onClickNormalized: (rowFrac: number, colFrac: number) => void;
  }> = [
    {
      plane: "axial",
      title: "Axial",
      axisLabel: "I → S",
      index: z,
      max: Math.max(0, nz - 1),
      setIndex: setZ,
      directions: "Top A · Bottom P · Left R · Right L",
      crosshairRowPct: ((ny - 1 - y) / Math.max(1, ny - 1)) * 100,
      crosshairColPct: ((nx - 1 - x) / Math.max(1, nx - 1)) * 100,
      onClickNormalized: (r, c) => {
        setY(Math.round((1 - r) * (ny - 1)));
        setX(Math.round((1 - c) * (nx - 1)));
      },
    },
    {
      plane: "coronal",
      title: "Coronal",
      axisLabel: "P → A",
      index: y,
      max: Math.max(0, ny - 1),
      setIndex: setY,
      directions: "Top S · Bottom I · Left R · Right L",
      crosshairRowPct: ((nz - 1 - z) / Math.max(1, nz - 1)) * 100,
      crosshairColPct: ((nx - 1 - x) / Math.max(1, nx - 1)) * 100,
      onClickNormalized: (r, c) => {
        setZ(Math.round((1 - r) * (nz - 1)));
        setX(Math.round((1 - c) * (nx - 1)));
      },
    },
    {
      plane: "sagittal",
      title: "Sagittal",
      axisLabel: "L → R",
      index: x,
      max: Math.max(0, nx - 1),
      setIndex: setX,
      directions: "Top S · Bottom I · Left A · Right P",
      crosshairRowPct: ((nz - 1 - z) / Math.max(1, nz - 1)) * 100,
      crosshairColPct: ((ny - 1 - y) / Math.max(1, ny - 1)) * 100,
      onClickNormalized: (r, c) => {
        setZ(Math.round((1 - r) * (nz - 1)));
        setY(Math.round((1 - c) * (ny - 1)));
      },
    },
  ];

  return (
    <div className="mpr-container">
      <div className="mpr-controls">
        <label className="control-field">
          <span>Window</span>
          <select
            className="apple-select"
            value={preset}
            onChange={(e) => setPreset(e.target.value as WindowPreset)}
          >
            <option value="auto">Auto (Whole Volume)</option>
            <option value="dental_bone">Dental Bone (-500 to 3000)</option>
            <option value="soft_tissue">Soft Tissue (-160 to 240)</option>
            <option value="custom">Custom</option>
          </select>
        </label>

        {preset === "custom" ? (
          <>
            <label className="control-field">
              <span>Center</span>
              <input
                type="number"
                className="apple-input"
                style={{ width: 88 }}
                value={customCenter}
                onChange={(e) => setCustomCenter(Number(e.target.value))}
              />
            </label>
            <label className="control-field">
              <span>Width</span>
              <input
                type="number"
                className="apple-input"
                style={{ width: 88 }}
                min={1}
                value={customWidth}
                onChange={(e) => setCustomWidth(Math.max(1, Number(e.target.value)))}
              />
            </label>
          </>
        ) : null}

        {jobId ? (
          <label className="control-field">
            <span>Mask Opacity ({Math.round(opacity * 100)}%)</span>
            <input
              type="range"
              className="apple-slider"
              min={0}
              max={1}
              step={0.05}
              value={opacity}
              onChange={(e) => setOpacity(Number(e.target.value))}
            />
          </label>
        ) : null}

        <label className="control-field" style={{ cursor: "pointer", marginLeft: "auto" }}>
          <input
            type="checkbox"
            checked={showCrosshair}
            onChange={(e) => setShowCrosshair(e.target.checked)}
          />
          <span>Linked Crosshair</span>
        </label>
      </div>

      <div className="mpr-grid">
        {panes.map((pane) => {
          const url = sliceImageUrl({
            volumeId: volume.volume_id,
            plane: pane.plane,
            index: pane.index,
            windowLow,
            windowHigh,
            jobId,
            opacity,
          });

          return (
            <div key={pane.plane} className="mpr-pane">
              <div className="mpr-pane-header">
                <span>
                  {pane.title}{" "}
                  <span style={{ fontWeight: 400, opacity: 0.6 }}>({pane.axisLabel})</span>
                </span>
                <span className="mpr-pane-index">
                  {pane.index} / {pane.max}
                </span>
              </div>

              <div
                className="mpr-image-stage"
                onWheel={(e) => {
                  e.preventDefault();
                  const delta = e.deltaY > 0 ? 1 : -1;
                  pane.setIndex(Math.max(0, Math.min(pane.max, pane.index + delta)));
                }}
                onClick={(e) => {
                  const rect = e.currentTarget.getBoundingClientRect();
                  const colFrac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
                  const rowFrac = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
                  pane.onClickNormalized(rowFrac, colFrac);
                }}
              >
                <img src={url} alt={`${pane.title} slice ${pane.index}`} draggable={false} />
                {showCrosshair ? (
                  <svg className="mpr-crosshair-svg" viewBox="0 0 100 100" preserveAspectRatio="none">
                    <line
                      x1="0"
                      y1={pane.crosshairRowPct}
                      x2="100"
                      y2={pane.crosshairRowPct}
                      stroke="#3edcff"
                      strokeWidth="0.45"
                      strokeOpacity="0.85"
                    />
                    <line
                      x1={pane.crosshairColPct}
                      y1="0"
                      x2={pane.crosshairColPct}
                      y2="100"
                      stroke="#ffcd4c"
                      strokeWidth="0.45"
                      strokeOpacity="0.85"
                    />
                  </svg>
                ) : null}
              </div>

              <input
                type="range"
                className="apple-slider"
                min={0}
                max={pane.max}
                value={pane.index}
                onChange={(e) => pane.setIndex(Number(e.target.value))}
              />
              <div className="mpr-directions">{pane.directions}</div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
