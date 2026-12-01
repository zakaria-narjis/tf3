from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import redis

from tf3_demo.config import DemoConfig
from tf3_demo.io import LoadedVolume, VolumeMetadata, image_array_zyx
from tf3_demo.pipeline import (
    friendly_error_message,
    get_cached_predictor,
    label_legend_csv,
    segment_loaded_volume,
)
from tf3_demo.render import extract_interactive_surfaces, render_turntable, structure_group

from .mesh_packer import pack_interactive_surfaces


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _job_state_key(job_id: str) -> str:
    return f"tf3:job:{job_id}:state"


def _job_logs_key(job_id: str) -> str:
    return f"tf3:job:{job_id}:logs"


def _job_events_channel(job_id: str) -> str:
    return f"tf3:job:{job_id}:events"


class JobReporter:
    """Publishes real-time phase transitions and structured logs to Redis."""

    def __init__(self, redis_client: redis.Redis, job_id: str) -> None:
        self.redis = redis_client
        self.job_id = job_id
        self.active_phase: str | None = None

    def _load_state(self) -> dict[str, Any]:
        raw = self.redis.get(_job_state_key(self.job_id))
        if not raw:
            raise RuntimeError(f"Job state missing in Redis for job_id={self.job_id}")
        return json.loads(raw)

    def _save_state(self, state: dict[str, Any]) -> None:
        state["updated_at"] = utc_now_iso()
        self.redis.set(_job_state_key(self.job_id), json.dumps(state), ex=86400 * 7)
        self.redis.publish(
            _job_events_channel(self.job_id),
            json.dumps({"type": "state", "data": state}),
        )

    def log(
        self,
        message: str,
        *,
        level: str = "info",
        phase: str | None = None,
        source: str = "worker",
    ) -> None:
        entry = {
            "timestamp": utc_now_iso(),
            "level": level,
            "source": source,
            "phase": phase,
            "message": message,
        }
        self.redis.rpush(_job_logs_key(self.job_id), json.dumps(entry))
        self.redis.expire(_job_logs_key(self.job_id), 86400 * 7)
        self.redis.publish(
            _job_events_channel(self.job_id),
            json.dumps({"type": "log", "data": entry}),
        )
        print(f"[{self.job_id}] [{level.upper()}] {f'({phase}) ' if phase else ''}{message}", flush=True)

    def update_phase(
        self,
        phase_id: str,
        status: str,
        message: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        meta = meta or {}
        if status == "running":
            self.active_phase = phase_id
        state = self._load_state()
        if state.get("status") == "queued":
            state["status"] = "running"

        for phase in state.get("phases", []):
            if phase.get("id") == phase_id:
                phase["status"] = status
                if message:
                    phase["detail"] = message
                if "duration_seconds" in meta and meta["duration_seconds"] is not None:
                    phase["duration_seconds"] = round(float(meta["duration_seconds"]), 2)
                break

        self._save_state(state)

        if message:
            level = meta.get("level") or ("phase" if status in ("completed", "running") else "info")
            if status == "failed":
                level = "error"
            self.log(message, level=level, phase=phase_id)

    def mark_completed(
        self,
        *,
        labels: list[dict[str, Any]],
        run_details: dict[str, Any],
        has_surfaces: bool,
        has_video: bool,
    ) -> None:
        state = self._load_state()
        state["status"] = "completed"
        state["labels"] = labels
        state["run_details"] = run_details
        state["has_surfaces"] = has_surfaces
        state["has_video"] = has_video
        self._save_state(state)
        self.log(
            f"Dental segmentation finished · {len(labels)} anatomical structures detected.",
            level="done",
            phase="reconstruction",
        )
        self.redis.publish(
            _job_events_channel(self.job_id),
            json.dumps({"type": "done", "data": state}),
        )

    def mark_failed(self, error_message: str) -> None:
        state = self._load_state()
        state["status"] = "failed"
        state["error"] = error_message
        if self.active_phase:
            for phase in state.get("phases", []):
                if phase.get("id") == self.active_phase and phase.get("status") != "completed":
                    phase["status"] = "failed"
                    phase["detail"] = error_message
        self._save_state(state)
        self.log(error_message, level="error", phase=self.active_phase)
        self.redis.publish(
            _job_events_channel(self.job_id),
            json.dumps({"type": "done", "data": state}),
        )


def _load_volume_from_shared(volume_dir: Path) -> LoadedVolume:
    import SimpleITK as sitk

    meta_path = volume_dir / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Volume metadata missing: {meta_path}")
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_dict = payload["metadata"]
    metadata = VolumeMetadata(
        source_format=meta_dict["source_format"],
        size_xyz=tuple(meta_dict["size_xyz"]),
        spacing_xyz=tuple(meta_dict["spacing_xyz"]),
        orientation=meta_dict["orientation"],
        intensity_min=float(meta_dict["intensity_min"]),
        intensity_max=float(meta_dict["intensity_max"]),
        intensity_p01=float(meta_dict["intensity_p01"]),
        intensity_p99=float(meta_dict["intensity_p99"]),
        voxel_count=int(meta_dict["voxel_count"]),
    )
    original = sitk.ReadImage(str(volume_dir / "original.nii.gz"))
    model_ras = sitk.ReadImage(str(volume_dir / "model_ras.nii.gz"))
    return LoadedVolume(
        case_id=payload["case_id"],
        original_image=original,
        model_image=model_ras,
        metadata=metadata,
        warnings=list(payload.get("warnings", [])),
    )


def execute_dental_job(
    job_payload: dict[str, Any],
    *,
    redis_client: redis.Redis,
    shared_data_dir: Path,
    config: DemoConfig | None = None,
    predictor: Any | None = None,
    checkpoint_sha256: str | None = None,
) -> None:
    config = config or DemoConfig()
    job_id = str(job_payload["job_id"])
    volume_id = str(job_payload["volume_id"])
    render_video = bool(job_payload.get("render_video", True))

    reporter = JobReporter(redis_client, job_id)
    volume_dir = shared_data_dir / "volumes" / volume_id
    job_dir = shared_data_dir / "jobs" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    try:
        reporter.log(f"Worker picked up Dental job {job_id} (volume={volume_id})", level="info")
        loaded = _load_volume_from_shared(volume_dir)

        # Phase 2: Model Loading
        reporter.update_phase(
            "model_loading",
            "running",
            "Checking CUDA runtime and loading 77-class ToothFairy3 checkpoint",
        )
        t0 = time.perf_counter()
        if predictor is None:
            predictor, checkpoint_sha256 = get_cached_predictor(config)
        model_seconds = time.perf_counter() - t0
        reporter.update_phase(
            "model_loading",
            "completed",
            f"77-class ToothFairy3 model ready ({(checkpoint_sha256 or 'test')[:12]}…)",
            {"duration_seconds": model_seconds},
        )

        # Phases 3, 4, 5: Preprocessing -> Sliding-Window Inference -> Postprocessing & NIfTI
        result = segment_loaded_volume(
            loaded,
            config=config,
            predictor=predictor,
            checkpoint_sha256=checkpoint_sha256,
            render_video=False,
            progress_callback=reporter.update_phase,
        )

        # Persist segmentation mask & fast mmap copy for API slice overlays
        import SimpleITK as sitk

        (job_dir / "mask.nii.gz").write_bytes(result.mask_nifti_bytes)
        sitk.WriteImage(result.mask_ras_image, str(job_dir / "mask_ras.nii.gz"), True)
        mask_ras_arr = np.asarray(image_array_zyx(result.mask_ras_image, copy=True), dtype=np.uint8)
        np.save(job_dir / "mask_ras.npy", mask_ras_arr)
        (job_dir / "labels.csv").write_bytes(label_legend_csv(result.labels))

        # Phase 6: 3D Reconstruction (Interactive Meshes + Turntable Video)
        reporter.update_phase(
            "reconstruction",
            "running",
            "Extracting smoothed 3D anatomy meshes for interactive WebGL viewer",
        )
        recon_started = time.perf_counter()
        has_surfaces = False
        has_video = False

        if result.labels:
            surfaces = extract_interactive_surfaces(result.mask_ras_image, config)
            manifest = pack_interactive_surfaces(surfaces, job_dir)
            has_surfaces = True
            reporter.log(
                f"Packed {len(manifest['surfaces'])} 3D structures "
                f"({manifest['total_triangles']:,} triangles, {manifest['total_bytes'] / (1024 * 1024):.2f} MiB)",
                level="info",
                phase="reconstruction",
            )

            if render_video:
                reporter.log("Rendering 360° H.264 turntable video…", level="info", phase="reconstruction")
                video_bytes = render_turntable(result.mask_ras_image, config)
                (job_dir / "turntable.mp4").write_bytes(video_bytes)
                has_video = True
        else:
            reporter.log(
                "No foreground structures detected; skipping 3D surface extraction and turntable video.",
                level="warn",
                phase="reconstruction",
            )

        recon_seconds = time.perf_counter() - recon_started
        result.timings_seconds["reconstruction"] = recon_seconds
        reporter.update_phase(
            "reconstruction",
            "completed",
            f"3D reconstruction completed in {recon_seconds:.2f}s",
            {"duration_seconds": recon_seconds},
        )

        labels_payload = [
            {
                "value": item.value,
                "name": item.name,
                "group": structure_group(item.value),
                "voxels": item.voxels,
                "volume_mm3": round(item.volume_mm3, 2),
                "color": item.color,
            }
            for item in result.labels
        ]
        run_details = {
            "timings_seconds": {
                key: round(val, 3) for key, val in result.timings_seconds.items()
            },
            "peak_vram_mib": round(result.peak_vram_mib, 1),
            "patch_batch_size": result.patch_batch_size,
            "logit_resample_device": result.logit_resample_device,
            "logit_chunk_size": result.logit_chunk_size,
            "checkpoint_sha256": result.checkpoint_sha256,
        }
        (job_dir / "result.json").write_text(
            json.dumps({"labels": labels_payload, "run_details": run_details}, indent=2),
            encoding="utf-8",
        )

        reporter.mark_completed(
            labels=labels_payload,
            run_details=run_details,
            has_surfaces=has_surfaces,
            has_video=has_video,
        )
    except Exception as exc:
        reporter.mark_failed(friendly_error_message(exc))
