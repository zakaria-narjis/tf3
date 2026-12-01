from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


PhaseStatus = Literal["pending", "running", "completed", "failed"]
JobStatus = Literal["queued", "running", "completed", "failed"]
LogLevel = Literal["info", "phase", "warn", "error", "done"]


class PhaseDefinition(BaseModel):
    id: str
    label: str
    short_label: str
    description: str


class PhaseState(BaseModel):
    id: str
    label: str
    short_label: str
    description: str
    status: PhaseStatus = "pending"
    duration_seconds: float | None = None
    detail: str | None = None


class TaskDefinition(BaseModel):
    id: str
    name: str
    subtitle: str
    description: str
    structure_count: int
    available: bool = True
    phases: list[PhaseDefinition]


class WorkerStatus(BaseModel):
    online: bool = False
    cuda_available: bool = False
    gpu_name: str | None = None
    vram_gib: float | None = None
    min_vram_gib: float = 8.0
    model_ready: bool = False
    checkpoint_sha256: str | None = None
    error: str | None = None
    updated_at: str | None = None


class HealthResponse(BaseModel):
    status: str
    redis_connected: bool
    worker: WorkerStatus


class SampleItem(BaseModel):
    id: str
    label: str
    description: str
    filename: str
    size_mb: float


class VolumeMetadataOut(BaseModel):
    source_format: str
    size_xyz: tuple[int, int, int]
    spacing_xyz: tuple[float, float, float]
    orientation: str
    model_orientation: str = "RAS"
    intensity_min: float
    intensity_max: float
    intensity_p01: float
    intensity_p99: float
    voxel_count: int


class VolumeResponse(BaseModel):
    volume_id: str
    case_id: str
    shape_zyx: tuple[int, int, int]
    metadata: VolumeMetadataOut
    warnings: list[str] = Field(default_factory=list)


class SampleLoadRequest(BaseModel):
    sample_id: str


class CreateJobRequest(BaseModel):
    task_id: str = "dental"
    volume_id: str
    render_video: bool = True


class LabelStatOut(BaseModel):
    value: int
    name: str
    group: str
    voxels: int
    volume_mm3: float
    color: str


class RunDetailsOut(BaseModel):
    timings_seconds: dict[str, float] = Field(default_factory=dict)
    peak_vram_mib: float = 0.0
    patch_batch_size: int = 1
    logit_resample_device: str = "cpu"
    logit_chunk_size: int = 0
    checkpoint_sha256: str = ""


class JobResponse(BaseModel):
    job_id: str
    task_id: str
    volume_id: str
    case_id: str
    status: JobStatus
    created_at: str
    updated_at: str
    phases: list[PhaseState]
    labels: list[LabelStatOut] = Field(default_factory=list)
    run_details: RunDetailsOut | None = None
    has_surfaces: bool = False
    has_video: bool = False
    error: str | None = None


class LogEntry(BaseModel):
    timestamp: str
    level: LogLevel = "info"
    source: str = "system"
    phase: str | None = None
    message: str
