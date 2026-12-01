import React, { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { Canvas, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import { Crosshair, Eye, EyeOff, Film, Loader2, RotateCcw, X } from "lucide-react";
import { downloadArtifactUrl, fetchSurfaceBundle } from "../api/client";
import type { SurfaceEntry, SurfaceManifest } from "../types/api";

interface Anatomy3DViewerProps {
  jobId: string;
  hasVideo: boolean;
  externalFocusLabel?: number | null;
  onClearExternalFocus?: () => void;
}

type CameraPreset = "anterior" | "posterior" | "left" | "right" | "superior";

interface BuiltMesh {
  entry: SurfaceEntry;
  geometry: THREE.BufferGeometry;
}

interface SceneProps {
  meshes: BuiltMesh[];
  center: [number, number, number];
  radius: number;
  selectedGroups: Set<string>;
  hiddenLabels: Set<number>;
  focusLabel: number | null;
  boneOpacityScale: number;
  cameraCommand: { preset: CameraPreset; nonce: number } | null;
  onHoverName: (name: string | null) => void;
  onSelectLabel: (label: number) => void;
}

const CameraRig: React.FC<{
  radius: number;
  command: { preset: CameraPreset; nonce: number } | null;
  controlsRef: React.RefObject<OrbitControlsImpl | null>;
}> = ({ radius, command, controlsRef }) => {
  const { camera } = useThree();

  useEffect(() => {
    const dist = Math.max(radius * 2.35, 80);
    const preset = command?.preset ?? "anterior";
    const positions: Record<CameraPreset, [number, number, number]> = {
      anterior: [0, -dist, dist * 0.25],
      posterior: [0, dist, dist * 0.25],
      left: [-dist, 0, dist * 0.15],
      right: [dist, 0, dist * 0.15],
      superior: [0, -dist * 0.08, dist * 1.15],
    };
    const [x, y, z] = positions[preset];
    camera.position.set(x, y, z);
    camera.up.set(0, 0, 1);
    camera.lookAt(0, 0, 0);
    if (controlsRef.current) {
      controlsRef.current.target.set(0, 0, 0);
      controlsRef.current.update();
    }
  }, [camera, command, controlsRef, radius]);

  return null;
};

const AnatomyScene: React.FC<SceneProps> = ({
  meshes,
  center,
  radius,
  selectedGroups,
  hiddenLabels,
  focusLabel,
  boneOpacityScale,
  cameraCommand,
  onHoverName,
  onSelectLabel,
}) => {
  const controlsRef = useRef<OrbitControlsImpl | null>(null);

  return (
    <>
      <color attach="background" args={["#0b0d11"]} />
      <ambientLight intensity={0.62} />
      <directionalLight position={[-180, -240, 300]} intensity={1.15} />
      <directionalLight position={[200, 180, -140]} intensity={0.55} />
      <directionalLight position={[0, -250, -160]} intensity={0.35} />

      <group position={[-center[0], -center[1], -center[2]]}>
        {meshes.map(({ entry, geometry }) => {
          const isVisible =
            focusLabel !== null
              ? entry.label === focusLabel
              : selectedGroups.has(entry.group) && !hiddenLabels.has(entry.label);
          if (!isVisible) return null;

          const baseOpacity =
            focusLabel !== null
              ? 1.0
              : entry.default_opacity < 0.99
              ? Math.max(0.08, Math.min(1.0, entry.default_opacity * boneOpacityScale))
              : 1.0;
          const transparent = baseOpacity < 0.99;

          return (
            <mesh
              key={entry.label}
              geometry={geometry}
              renderOrder={transparent ? 2 : 1}
              onPointerOver={(e) => {
                e.stopPropagation();
                onHoverName(`${entry.name} (Label ${entry.label})`);
              }}
              onPointerOut={() => onHoverName(null)}
              onDoubleClick={(e) => {
                e.stopPropagation();
                onSelectLabel(entry.label);
              }}
            >
              <meshStandardMaterial
                color={entry.color}
                roughness={0.44}
                metalness={0.06}
                transparent={transparent}
                opacity={baseOpacity}
                depthWrite={!transparent}
                side={THREE.DoubleSide}
              />
            </mesh>
          );
        })}
      </group>

      <OrbitControls
        ref={controlsRef}
        makeDefault
        enableDamping
        dampingFactor={0.08}
        minDistance={Math.max(radius * 0.4, 20)}
        maxDistance={Math.max(radius * 6.5, 450)}
      />
      <CameraRig radius={radius} command={cameraCommand} controlsRef={controlsRef} />
    </>
  );
};

export const Anatomy3DViewer: React.FC<Anatomy3DViewerProps> = ({
  jobId,
  hasVideo,
  externalFocusLabel,
  onClearExternalFocus,
}) => {
  const [manifest, setManifest] = useState<SurfaceManifest | null>(null);
  const [meshes, setMeshes] = useState<BuiltMesh[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [selectedGroups, setSelectedGroups] = useState<Set<string>>(
    () => new Set(["Jaws", "Teeth", "Canals", "Restorations"])
  );
  const [hiddenLabels, setHiddenLabels] = useState<Set<number>>(() => new Set());
  const [focusLabel, setFocusLabel] = useState<number | null>(null);
  const [boneOpacityScale, setBoneOpacityScale] = useState(1.0);
  const [searchQuery, setSearchQuery] = useState("");
  const [hoveredName, setHoveredName] = useState<string | null>(null);
  const [cameraCommand, setCameraCommand] = useState<{ preset: CameraPreset; nonce: number }>({
    preset: "anterior",
    nonce: 0,
  });
  const [showVideoModal, setShowVideoModal] = useState(false);

  useEffect(() => {
    if (externalFocusLabel !== undefined && externalFocusLabel !== null) {
      setFocusLabel(externalFocusLabel);
    }
  }, [externalFocusLabel]);

  useEffect(() => {
    let cancelled = false;
    const createdGeometries: THREE.BufferGeometry[] = [];

    setLoading(true);
    setError(null);

    fetchSurfaceBundle(jobId)
      .then(({ manifest: loadedManifest, buffer }) => {
        if (cancelled) return;
        const built: BuiltMesh[] = loadedManifest.surfaces.map((entry) => {
          const positions = new Float32Array(
            buffer,
            entry.vertex_offset,
            entry.vertex_count * 3
          );
          const indices = new Uint32Array(
            buffer,
            entry.index_offset,
            entry.index_count
          );
          const geometry = new THREE.BufferGeometry();
          geometry.setAttribute("position", new THREE.BufferAttribute(positions.slice(), 3));
          geometry.setIndex(new THREE.BufferAttribute(indices.slice(), 1));
          geometry.computeVertexNormals();
          createdGeometries.push(geometry);
          return { entry, geometry };
        });

        setManifest(loadedManifest);
        setMeshes(built);
        setSelectedGroups(new Set(loadedManifest.default_groups));
        setHiddenLabels(new Set());
        setLoading(false);
      })
      .catch((err) => {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : String(err));
        setLoading(false);
      });

    return () => {
      cancelled = true;
      createdGeometries.forEach((g) => g.dispose());
    };
  }, [jobId]);

  const availableGroups = useMemo(() => {
    if (!manifest) return [];
    const present = new Set(manifest.surfaces.map((s) => s.group));
    return manifest.groups.filter((g) => present.has(g));
  }, [manifest]);

  const radius = useMemo(() => {
    if (!manifest) return 80;
    const [ex, ey, ez] = manifest.bounds.extent;
    return Math.max(Math.hypot(ex, ey, ez) * 0.5, 40);
  }, [manifest]);

  const filteredLegend = useMemo(() => {
    if (!manifest) return [];
    const q = searchQuery.trim().toLowerCase();
    return manifest.surfaces.filter((s) => {
      if (!q) return true;
      return (
        s.name.toLowerCase().includes(q) ||
        s.group.toLowerCase().includes(q) ||
        String(s.label) === q
      );
    });
  }, [manifest, searchQuery]);

  const toggleGroup = (group: string) => {
    setFocusLabel(null);
    onClearExternalFocus?.();
    setSelectedGroups((prev) => {
      const next = new Set(prev);
      if (next.has(group)) next.delete(group);
      else next.add(group);
      return next;
    });
  };

  const toggleLabelVisibility = (label: number) => {
    if (focusLabel !== null) {
      setFocusLabel(null);
      onClearExternalFocus?.();
    }
    setHiddenLabels((prev) => {
      const next = new Set(prev);
      if (next.has(label)) next.delete(label);
      else next.add(label);
      return next;
    });
  };

  const triggerCamera = (preset: CameraPreset) => {
    setCameraCommand((prev) => ({ preset, nonce: prev.nonce + 1 }));
  };

  if (loading) {
    return (
      <div
        className="viewer-3d-layout"
        style={{ alignItems: "center", justifyContent: "center", color: "#e5e7eb", gap: 10 }}
      >
        <Loader2 size={22} className="spin" />
        <span>Loading 3D dental anatomy meshes…</span>
      </div>
    );
  }

  if (error || !manifest) {
    return (
      <div
        className="viewer-3d-layout"
        style={{ alignItems: "center", justifyContent: "center", color: "#fca5a5", padding: 24 }}
      >
        {error || "3D surface geometry is unavailable for this job."}
      </div>
    );
  }

  return (
    <div className="viewer-3d-layout">
      <div className="viewer-3d-canvas-wrap">
        {/* Top Floating Glass Controls */}
        <div className="viewer-3d-hud-top">
          <div className="viewer-hud-group">
            {availableGroups.map((group) => (
              <button
                key={group}
                type="button"
                className={`group-chip ${focusLabel === null && selectedGroups.has(group) ? "active" : ""}`}
                onClick={() => toggleGroup(group)}
              >
                {group}
              </button>
            ))}
            {focusLabel !== null ? (
              <button
                type="button"
                className="group-chip active"
                style={{ background: "#34c759", borderColor: "#34c759" }}
                onClick={() => {
                  setFocusLabel(null);
                  onClearExternalFocus?.();
                }}
              >
                Show All
              </button>
            ) : null}
          </div>

          <div className="viewer-hud-group">
            {(["anterior", "posterior", "left", "right", "superior"] as CameraPreset[]).map((p) => (
              <button
                key={p}
                type="button"
                className="camera-btn"
                onClick={() => triggerCamera(p)}
              >
                {p[0].toUpperCase() + p.slice(1)}
              </button>
            ))}
            <button
              type="button"
              className="camera-btn"
              title="Reset view"
              onClick={() => triggerCamera("anterior")}
            >
              <RotateCcw size={12} />
            </button>
            {hasVideo ? (
              <button
                type="button"
                className="camera-btn"
                style={{
                  background: "rgba(0, 113, 227, 0.85)",
                  color: "#fff",
                  display: "inline-flex",
                  alignItems: "center",
                  gap: 5,
                }}
                onClick={() => setShowVideoModal(true)}
              >
                <Film size={12} />
                Turntable
              </button>
            ) : null}
          </div>
        </div>

        <Canvas
          camera={{ fov: 36, near: 1, far: 4000 }}
          dpr={[1, 2]}
          gl={{ antialias: true, powerPreference: "high-performance" }}
        >
          <AnatomyScene
            meshes={meshes}
            center={manifest.bounds.center}
            radius={radius}
            selectedGroups={selectedGroups}
            hiddenLabels={hiddenLabels}
            focusLabel={focusLabel}
            boneOpacityScale={boneOpacityScale}
            cameraCommand={cameraCommand}
            onHoverName={setHoveredName}
            onSelectLabel={(label) =>
              setFocusLabel((prev) => (prev === label ? null : label))
            }
          />
        </Canvas>

        {/* Bottom Floating Hint & Hover Readout */}
        <div className="viewer-3d-hud-bottom">
          <div className="viewer-hint">
            {hoveredName
              ? hoveredName
              : "Drag to orbit · Scroll to zoom · Right-drag to pan · Double-click structure to isolate"}
          </div>
          <div className="viewer-hud-group" style={{ padding: "5px 10px" }}>
            <span style={{ fontSize: 11, color: "rgba(255,255,255,0.75)" }}>Bone opacity</span>
            <input
              type="range"
              className="apple-slider"
              min={0.2}
              max={2.4}
              step={0.1}
              value={boneOpacityScale}
              onChange={(e) => setBoneOpacityScale(Number(e.target.value))}
              style={{ width: 84 }}
            />
          </div>
        </div>
      </div>

      {/* Interactive Structure Legend Drawer */}
      <aside className="legend-sidebar" aria-label="Detected 3D structures">
        <div className="legend-header">
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
            <span style={{ fontSize: 12.5, fontWeight: 600 }}>
              Structures ({manifest.surfaces.length})
            </span>
            {focusLabel !== null ? (
              <button
                type="button"
                className="camera-btn"
                onClick={() => {
                  setFocusLabel(null);
                  onClearExternalFocus?.();
                }}
              >
                Clear Focus
              </button>
            ) : null}
          </div>
          <input
            type="text"
            className="legend-search"
            placeholder="Filter teeth, canals, jaws…"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
          />
        </div>
        <div className="legend-list">
          {filteredLegend.map((entry) => {
            const isFocused = focusLabel === entry.label;
            const isHidden =
              focusLabel !== null
                ? !isFocused
                : !selectedGroups.has(entry.group) || hiddenLabels.has(entry.label);

            return (
              <div
                key={entry.label}
                className={`legend-item ${isFocused ? "focused" : ""} ${isHidden ? "hidden-item" : ""}`}
                onClick={() => toggleLabelVisibility(entry.label)}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0 }}>
                  <span className="color-swatch" style={{ background: entry.color }} />
                  <span
                    style={{
                      whiteSpace: "nowrap",
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                    }}
                    title={`${entry.name} (${entry.group})`}
                  >
                    {entry.name}
                  </span>
                </div>
                <div style={{ display: "inline-flex", alignItems: "center", gap: 4, flexShrink: 0 }}>
                  <button
                    type="button"
                    className="camera-btn"
                    style={{ padding: "3px 5px" }}
                    title={isFocused ? "Exit isolate" : "Isolate structure"}
                    onClick={(e) => {
                      e.stopPropagation();
                      setFocusLabel((prev) => (prev === entry.label ? null : entry.label));
                    }}
                  >
                    <Crosshair size={11} />
                  </button>
                  {isHidden ? <EyeOff size={12} opacity={0.55} /> : <Eye size={12} opacity={0.85} />}
                </div>
              </div>
            );
          })}
        </div>
      </aside>

      {/* Turntable MP4 Modal */}
      {showVideoModal && hasVideo ? (
        <div className="modal-backdrop" onClick={() => setShowVideoModal(false)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <strong style={{ fontSize: 15 }}>360° 3D Turntable Render</strong>
              <button
                type="button"
                className="icon-btn"
                onClick={() => setShowVideoModal(false)}
                aria-label="Close turntable video"
              >
                <X size={18} />
              </button>
            </div>
            <div style={{ background: "#090d12", padding: 12 }}>
              <video
                src={downloadArtifactUrl(jobId, "video")}
                controls
                autoPlay
                loop
                muted
                style={{ width: "100%", borderRadius: 12, display: "block" }}
              />
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
};
