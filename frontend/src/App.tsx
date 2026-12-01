import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  Box,
  Layers,
  Loader2,
  PanelLeftOpen,
  Play,
  Table2,
} from "lucide-react";
import {
  createSegmentationJob,
  fetchHealth,
  fetchSamples,
  fetchTasks,
  loadBuiltInSample,
  subscribeToJobEvents,
  uploadVolumeWithProgress,
} from "./api/client";
import { Anatomy3DViewer } from "./components/Anatomy3DViewer";
import { LogConsole } from "./components/LogConsole";
import { PhaseBar } from "./components/PhaseBar";
import { ResultsPanel } from "./components/ResultsPanel";
import { Sidebar } from "./components/Sidebar";
import { SliceExplorer } from "./components/SliceExplorer";
import { UploadPanel } from "./components/UploadPanel";
import { VolumeBanner } from "./components/VolumeBanner";
import type {
  HealthResponse,
  JobResponse,
  LogEntry,
  PhaseState,
  SampleItem,
  TaskDefinition,
  VolumeResponse,
} from "./types/api";

type WorkspaceTab = "3d" | "slices" | "results";

function makeLocalLog(
  level: LogEntry["level"],
  message: string,
  phase: string | null = null
): LogEntry {
  return {
    timestamp: new Date().toISOString(),
    level,
    source: "ui",
    phase,
    message,
  };
}

export default function App() {
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [tasks, setTasks] = useState<TaskDefinition[]>([]);
  const [selectedTaskId, setSelectedTaskId] = useState("dental");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [samples, setSamples] = useState<SampleItem[]>([]);

  const [volume, setVolume] = useState<VolumeResponse | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<number | null>(null);

  const [job, setJob] = useState<JobResponse | null>(null);
  const [streaming, setStreaming] = useState(false);
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const [activeTab, setActiveTab] = useState<WorkspaceTab>("slices");
  const [focus3DLabel, setFocus3DLabel] = useState<number | null>(null);

  const unsubscribeRef = useRef<(() => void) | null>(null);

  const pushLog = useCallback(
    (level: LogEntry["level"], message: string, phase: string | null = null) => {
      setLogs((prev) => [...prev, makeLocalLog(level, message, phase)]);
    },
    []
  );

  // Initial load of tasks, samples, and periodic worker health polling
  useEffect(() => {
    fetchTasks()
      .then((list) => {
        setTasks(list);
        if (list.length && !list.some((t) => t.id === selectedTaskId)) {
          setSelectedTaskId(list[0].id);
        }
      })
      .catch((err) => setErrorBanner(`Unable to reach API: ${err.message}`));

    fetchSamples()
      .then(setSamples)
      .catch(() => setSamples([]));

    const pollHealth = () => {
      fetchHealth()
        .then(setHealth)
        .catch(() => setHealth(null));
    };
    pollHealth();
    const timer = window.setInterval(pollHealth, 6000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    return () => {
      unsubscribeRef.current?.();
    };
  }, []);

  const selectedTask = useMemo(
    () => tasks.find((t) => t.id === selectedTaskId) ?? tasks[0] ?? null,
    [tasks, selectedTaskId]
  );

  // Compute live phases shown in the top PhaseBar rectangles
  const displayedPhases: PhaseState[] = useMemo(() => {
    if (job) return job.phases;
    if (!selectedTask) return [];
    return selectedTask.phases.map((phase) => {
      if (phase.id === "ingestion" && volume) {
        return {
          ...phase,
          status: "completed",
          duration_seconds: null,
          detail: `${volume.case_id} validated in RAS space`,
        };
      }
      if (phase.id === "ingestion" && uploading) {
        return {
          ...phase,
          status: "running",
          duration_seconds: null,
          detail:
            uploadProgress !== null && uploadProgress < 100
              ? `Uploading (${uploadProgress}%)`
              : "Validating CBCT geometry…",
        };
      }
      return {
        ...phase,
        status: "pending",
        duration_seconds: null,
        detail: null,
      };
    });
  }, [job, selectedTask, volume, uploading, uploadProgress]);

  const handleVolumeReady = useCallback(
    (loaded: VolumeResponse) => {
      unsubscribeRef.current?.();
      unsubscribeRef.current = null;
      setStreaming(false);
      setJob(null);
      setFocus3DLabel(null);
      setVolume(loaded);
      setActiveTab("slices");
      setErrorBanner(null);
      pushLog(
        "phase",
        `Volume '${loaded.case_id}' ingested (${loaded.metadata.size_xyz.join("×")}, ${loaded.metadata.orientation} → RAS).`,
        "ingestion"
      );
    },
    [pushLog]
  );

  const handleUploadFile = async (file: File) => {
    setErrorBanner(null);
    setUploading(true);
    setUploadProgress(0);
    pushLog("info", `Uploading CBCT volume '${file.name}'…`, "ingestion");
    try {
      const loaded = await uploadVolumeWithProgress(file, setUploadProgress);
      handleVolumeReady(loaded);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setErrorBanner(message);
      pushLog("error", message, "ingestion");
    } finally {
      setUploading(false);
      setUploadProgress(null);
    }
  };

  const handleSelectSample = async (sampleId: string) => {
    setErrorBanner(null);
    setUploading(true);
    setUploadProgress(null);
    pushLog("info", `Loading built-in ToothFairy3 sample '${sampleId}'…`, "ingestion");
    try {
      const loaded = await loadBuiltInSample(sampleId);
      handleVolumeReady(loaded);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setErrorBanner(message);
      pushLog("error", message, "ingestion");
    } finally {
      setUploading(false);
    }
  };

  const handleRunSegmentation = async () => {
    if (!volume || !selectedTask) return;
    setErrorBanner(null);
    unsubscribeRef.current?.();
    setLogs([]);

    try {
      const created = await createSegmentationJob(selectedTask.id, volume.volume_id, true);
      setJob(created);
      setStreaming(true);

      unsubscribeRef.current = subscribeToJobEvents(created.job_id, {
        onState: (updatedJob) => {
          setJob(updatedJob);
        },
        onLog: (entry) => {
          setLogs((prev) => {
            const exists = prev.some(
              (item) => item.timestamp === entry.timestamp && item.message === entry.message
            );
            return exists ? prev : [...prev, entry];
          });
        },
        onDone: (finalJob) => {
          setJob(finalJob);
          setStreaming(false);
          if (finalJob.status === "completed") {
            if (finalJob.has_surfaces) {
              setActiveTab("3d");
            }
          } else if (finalJob.error) {
            setErrorBanner(finalJob.error);
          }
        },
        onError: () => {
          setStreaming(false);
        },
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setErrorBanner(message);
      pushLog("error", message);
    }
  };

  const isRunning = job?.status === "queued" || job?.status === "running";
  const isCompleted = job?.status === "completed";

  return (
    <div className="app-shell">
      <Sidebar
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed(true)}
        tasks={tasks}
        selectedTaskId={selectedTaskId}
        onSelectTask={setSelectedTaskId}
        health={health}
      />

      <div className="workspace-column">
        {/* Top Apple Glass Header */}
        <header className="top-header">
          <div className="header-left">
            {sidebarCollapsed ? (
              <button
                type="button"
                className="icon-btn bordered"
                onClick={() => setSidebarCollapsed(false)}
                title="Show tasks sidebar"
                aria-label="Show tasks sidebar"
              >
                <PanelLeftOpen size={17} />
              </button>
            ) : null}
            <h1 className="page-title">
              {selectedTask ? `${selectedTask.name} Segmentation` : "Segmentation"}
            </h1>
            {selectedTask ? <span className="page-badge">{selectedTask.subtitle}</span> : null}
          </div>

          <div className="header-actions">
            <button
              type="button"
              className="btn-apple-primary"
              disabled={!volume || isRunning || uploading}
              onClick={handleRunSegmentation}
            >
              {isRunning ? (
                <>
                  <Loader2 size={15} className="spin" />
                  Running Segmentation…
                </>
              ) : (
                <>
                  <Play size={14} fill="currentColor" />
                  {isCompleted ? "Run Again" : "Run Segmentation"}
                </>
              )}
            </button>
          </div>
        </header>

        {/* Top Phase Progress Rectangles */}
        <PhaseBar phases={displayedPhases} />

        {/* Center Visualization Stage */}
        <main className="center-stage">
          {errorBanner ? (
            <div className="error-banner">
              <AlertCircle size={16} style={{ flexShrink: 0 }} />
              <span>{errorBanner}</span>
            </div>
          ) : null}

          {!volume ? (
            <UploadPanel
              samples={samples}
              uploading={uploading}
              uploadProgress={uploadProgress}
              onUploadFile={handleUploadFile}
              onSelectSample={handleSelectSample}
            />
          ) : (
            <>
              <VolumeBanner
                volume={volume}
                busy={Boolean(isRunning || uploading)}
                onChangeVolume={() => {
                  unsubscribeRef.current?.();
                  setStreaming(false);
                  setJob(null);
                  setVolume(null);
                  setFocus3DLabel(null);
                }}
              />

              <section className="workspace-card">
                <div className="workspace-toolbar">
                  <div className="segmented-control" role="tablist">
                    <button
                      type="button"
                      role="tab"
                      aria-selected={activeTab === "3d"}
                      className={`segmented-btn ${activeTab === "3d" ? "active" : ""}`}
                      disabled={!isCompleted || !job?.has_surfaces}
                      onClick={() => setActiveTab("3d")}
                    >
                      <Box size={14} />
                      Interactive 3D
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={activeTab === "slices"}
                      className={`segmented-btn ${activeTab === "slices" ? "active" : ""}`}
                      onClick={() => setActiveTab("slices")}
                    >
                      <Layers size={14} />
                      Slice Explorer (MPR)
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={activeTab === "results"}
                      className={`segmented-btn ${activeTab === "results" ? "active" : ""}`}
                      disabled={!isCompleted}
                      onClick={() => setActiveTab("results")}
                    >
                      <Table2 size={14} />
                      Structures {isCompleted && job ? `(${job.labels.length})` : ""}
                    </button>
                  </div>

                  <span style={{ fontSize: 12, color: "var(--apple-ink-secondary)" }}>
                    {isCompleted && job
                      ? `Completed · ${job.labels.length} anatomical structures segmented`
                      : isRunning
                      ? "GPU worker is processing CBCT volume — inspect slices while waiting"
                      : "Inspect CBCT slices below, then click Run Segmentation"}
                  </span>
                </div>

                {activeTab === "3d" && isCompleted && job?.has_surfaces ? (
                  <Anatomy3DViewer
                    jobId={job.job_id}
                    hasVideo={job.has_video}
                    externalFocusLabel={focus3DLabel}
                    onClearExternalFocus={() => setFocus3DLabel(null)}
                  />
                ) : activeTab === "results" && isCompleted && job ? (
                  <ResultsPanel
                    job={job}
                    onInspectIn3D={(label) => {
                      setFocus3DLabel(label);
                      setActiveTab("3d");
                    }}
                  />
                ) : (
                  <SliceExplorer
                    volume={volume}
                    jobId={isCompleted && job ? job.job_id : null}
                  />
                )}
              </section>
            </>
          )}
        </main>

        {/* Bottom Minimizable Log Console */}
        <LogConsole logs={logs} streaming={streaming} onClear={() => setLogs([])} />
      </div>
    </div>
  );
}
