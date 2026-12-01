import React, { useRef, useState } from "react";
import { FileUp, Loader2, Sparkles } from "lucide-react";
import type { SampleItem } from "../types/api";

interface UploadPanelProps {
  samples: SampleItem[];
  uploading: boolean;
  uploadProgress: number | null;
  onUploadFile: (file: File) => void;
  onSelectSample: (sampleId: string) => void;
}

export const UploadPanel: React.FC<UploadPanelProps> = ({
  samples,
  uploading,
  uploadProgress,
  onUploadFile,
  onSelectSample,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);

  const handleFiles = (files: FileList | null) => {
    if (!files || !files.length || uploading) return;
    onUploadFile(files[0]);
  };

  return (
    <div className="upload-hero">
      <div
        className={`upload-dropzone ${dragging ? "dragging" : ""}`}
        role="button"
        tabIndex={0}
        onClick={() => !uploading && inputRef.current?.click()}
        onKeyDown={(e) => {
          if ((e.key === "Enter" || e.key === " ") && !uploading) {
            inputRef.current?.click();
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          handleFiles(e.dataTransfer.files);
        }}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".nii,.nii.gz,.gz,.zip"
          style={{ display: "none" }}
          onChange={(e) => handleFiles(e.target.files)}
        />
        <div className="upload-icon-circle">
          {uploading ? <Loader2 size={26} className="spin" /> : <FileUp size={26} />}
        </div>
        <h2 className="upload-title">
          {uploading
            ? uploadProgress !== null && uploadProgress < 100
              ? `Uploading CBCT Volume… ${uploadProgress}%`
              : "Validating & Reorienting Volume to RAS…"
            : "Upload a Dental CBCT Scan"}
        </h2>
        <p className="upload-subtitle">
          Drop a 3D <code>.nii</code>, <code>.nii.gz</code>, or single-series DICOM{" "}
          <code>.zip</code> archive here, or click to browse. Original voxel geometry is preserved
          for export.
        </p>
        {!uploading ? (
          <span className="btn-apple-primary" style={{ marginTop: 6 }}>
            Choose CBCT File
          </span>
        ) : null}
      </div>

      {samples.length > 0 ? (
        <div className="sample-section">
          <div className="sample-section-header" style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <Sparkles size={13} />
            Built-in ToothFairy3 Samples
          </div>
          <div className="sample-grid">
            {samples.map((sample) => (
              <button
                key={sample.id}
                type="button"
                className="sample-card"
                disabled={uploading}
                onClick={() => onSelectSample(sample.id)}
              >
                <span className="sample-card-title">{sample.label}</span>
                <span className="sample-card-desc">{sample.description}</span>
                <span className="sample-card-meta">
                  {sample.filename} · {sample.size_mb.toFixed(1)} MB
                </span>
              </button>
            ))}
          </div>
        </div>
      ) : null}
    </div>
  );
};
