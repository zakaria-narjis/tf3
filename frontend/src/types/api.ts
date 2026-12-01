export type PhaseStatus = "pending" | "running" | "completed" | "failed";
export type JobStatus = "queued" | "running" | "completed" | "failed";
export type LogLevel = "info" | "phase" | "warn" | "error" | "done";
export type Plane = "axial" | "coronal" | "sagittal";

export interface PhaseDefinition {
  id: string;
  label: string;
  short_label: string;
  description: string;
}

export interface PhaseState extends PhaseDefinition {
  status: PhaseStatus;
  duration_seconds: number | null;
  detail: string | null;
}

export interface TaskDefinition {
  id: string;
  name: string;
  subtitle: string;
  description: string;
  structure_count: number;
  available: boolean;
  phases: PhaseDefinition[];
}

export interface WorkerStatus {
  online: boolean;
  cuda_available: boolean;
  gpu_name: string | null;
  vram_gib: number | null;
  min_vram_gib: number;
  model_ready: boolean;
  checkpoint_sha256: string | null;
  error: string | null;
  updated_at: string | null;
}

export interface HealthResponse {
  status: string;
  redis_connected: boolean;
  worker: WorkerStatus;
}

export interface SampleItem {
  id: string;
  label: string;
  description: string;
  filename: string;
  size_mb: number;
}

export interface VolumeMetadata {
  source_format: string;
  size_xyz: [number, number, number];
  spacing_xyz: [number, number, number];
  orientation: string;
  model_orientation: string;
  intensity_min: number;
  intensity_max: number;
  intensity_p01: number;
  intensity_p99: number;
  voxel_count: number;
}

export interface VolumeResponse {
  volume_id: string;
  case_id: string;
  shape_zyx: [number, number, number];
  metadata: VolumeMetadata;
  warnings: string[];
}

export interface LabelStat {
  value: number;
  name: string;
  group: string;
  voxels: number;
  volume_mm3: number;
  color: string;
}

export interface RunDetails {
  timings_seconds: Record<string, number>;
  peak_vram_mib: number;
  patch_batch_size: number;
  logit_resample_device: string;
  logit_chunk_size: number;
  checkpoint_sha256: string;
}

export interface JobResponse {
  job_id: string;
  task_id: string;
  volume_id: string;
  case_id: string;
  status: JobStatus;
  created_at: string;
  updated_at: string;
  phases: PhaseState[];
  labels: LabelStat[];
  run_details: RunDetails | null;
  has_surfaces: boolean;
  has_video: boolean;
  error: string | null;
}

export interface LogEntry {
  timestamp: string;
  level: LogLevel;
  source: string;
  phase: string | null;
  message: string;
}

export interface SurfaceEntry {
  label: number;
  name: string;
  group: string;
  color: string;
  rgb: [number, number, number];
  default_opacity: number;
  vertex_offset: number;
  vertex_count: number;
  index_offset: number;
  index_count: number;
  triangle_count: number;
}

export interface SurfaceManifest {
  version: number;
  groups: string[];
  default_groups: string[];
  total_bytes: number;
  total_triangles: number;
  bounds: {
    min: [number, number, number];
    max: [number, number, number];
    center: [number, number, number];
    extent: [number, number, number];
  };
  surfaces: SurfaceEntry[];
}
