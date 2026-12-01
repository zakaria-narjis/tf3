import type {
  HealthResponse,
  JobResponse,
  LogEntry,
  Plane,
  SampleItem,
  SurfaceManifest,
  TaskDefinition,
  VolumeResponse,
} from "../types/api";

async function parseJsonOrThrow<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const data = await response.json();
      if (data?.detail) detail = String(data.detail);
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch("/api/health");
  return parseJsonOrThrow<HealthResponse>(res);
}

export async function fetchTasks(): Promise<TaskDefinition[]> {
  const res = await fetch("/api/tasks");
  return parseJsonOrThrow<TaskDefinition[]>(res);
}

export async function fetchSamples(): Promise<SampleItem[]> {
  const res = await fetch("/api/samples");
  return parseJsonOrThrow<SampleItem[]>(res);
}

export function uploadVolumeWithProgress(
  file: File,
  onProgress?: (percent: number) => void
): Promise<VolumeResponse> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/volumes/upload");

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && onProgress) {
        onProgress(Math.round((event.loaded / event.total) * 100));
      }
    };

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText) as VolumeResponse);
        } catch (err) {
          reject(new Error("Invalid server response after upload"));
        }
      } else {
        try {
          const parsed = JSON.parse(xhr.responseText);
          reject(new Error(parsed?.detail || `Upload failed (${xhr.status})`));
        } catch {
          reject(new Error(`Upload failed (${xhr.status})`));
        }
      }
    };

    xhr.onerror = () => reject(new Error("Network error while uploading CBCT volume"));

    const formData = new FormData();
    formData.append("file", file);
    xhr.send(formData);
  });
}

export async function loadBuiltInSample(sampleId: string): Promise<VolumeResponse> {
  const res = await fetch("/api/volumes/sample", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sample_id: sampleId }),
  });
  return parseJsonOrThrow<VolumeResponse>(res);
}

export async function createSegmentationJob(
  taskId: string,
  volumeId: string,
  renderVideo = true
): Promise<JobResponse> {
  const res = await fetch("/api/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      task_id: taskId,
      volume_id: volumeId,
      render_video: renderVideo,
    }),
  });
  return parseJsonOrThrow<JobResponse>(res);
}

export function sliceImageUrl(params: {
  volumeId: string;
  plane: Plane;
  index: number;
  windowLow: number;
  windowHigh: number;
  jobId?: string | null;
  opacity: number;
}): string {
  const query = new URLSearchParams({
    plane: params.plane,
    index: String(params.index),
    window_low: String(Math.round(params.windowLow)),
    window_high: String(Math.round(params.windowHigh)),
    opacity: params.opacity.toFixed(2),
  });
  if (params.jobId) {
    query.set("job_id", params.jobId);
  }
  return `/api/volumes/${encodeURIComponent(params.volumeId)}/slice?${query.toString()}`;
}

export async function fetchSurfaceBundle(
  jobId: string
): Promise<{ manifest: SurfaceManifest; buffer: ArrayBuffer }> {
  const [manifestRes, binRes] = await Promise.all([
    fetch(`/api/jobs/${encodeURIComponent(jobId)}/surfaces`),
    fetch(`/api/jobs/${encodeURIComponent(jobId)}/surfaces.bin`),
  ]);
  const manifest = await parseJsonOrThrow<SurfaceManifest>(manifestRes);
  if (!binRes.ok) {
    throw new Error(`Failed to load 3D surface geometry (${binRes.status})`);
  }
  const buffer = await binRes.arrayBuffer();
  return { manifest, buffer };
}

export function downloadArtifactUrl(jobId: string, artifact: "mask" | "video" | "legend"): string {
  return `/api/jobs/${encodeURIComponent(jobId)}/download/${artifact}`;
}

export function subscribeToJobEvents(
  jobId: string,
  handlers: {
    onState: (job: JobResponse) => void;
    onLog: (entry: LogEntry) => void;
    onDone: (job: JobResponse) => void;
    onError?: () => void;
  }
): () => void {
  const source = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/events`);

  source.addEventListener("state", (event) => {
    try {
      handlers.onState(JSON.parse((event as MessageEvent).data) as JobResponse);
    } catch {
      // ignore parse errors
    }
  });

  source.addEventListener("log", (event) => {
    try {
      handlers.onLog(JSON.parse((event as MessageEvent).data) as LogEntry);
    } catch {
      // ignore
    }
  });

  source.addEventListener("done", (event) => {
    try {
      handlers.onDone(JSON.parse((event as MessageEvent).data) as JobResponse);
    } catch {
      // ignore
    }
    source.close();
  });

  source.onerror = () => {
    handlers.onError?.();
  };

  return () => source.close();
}
