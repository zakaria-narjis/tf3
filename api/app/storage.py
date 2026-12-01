from __future__ import annotations

import io
import json
import threading
import uuid
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from tf3_demo.io import LoadedVolume, image_array_zyx
from tf3_demo.render import overlay_slice, radiological_mpr_slices

from .config import ApiSettings
from .schemas import VolumeMetadataOut, VolumeResponse

Plane = Literal["axial", "coronal", "sagittal"]


class VolumeNotFoundError(FileNotFoundError):
    pass


class JobArtifactNotFoundError(FileNotFoundError):
    pass


class SharedStorage:
    """Manages shared disk volumes, job artifacts, and fast memory-mapped slice reads."""

    def __init__(self, settings: ApiSettings) -> None:
        self.settings = settings
        self.settings.ensure_dirs()
        self._lock = threading.Lock()
        self._array_cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def volume_dir(self, volume_id: str) -> Path:
        return self.settings.shared_data_dir / "volumes" / volume_id

    def job_dir(self, job_id: str) -> Path:
        return self.settings.shared_data_dir / "jobs" / job_id

    def save_loaded_volume(self, loaded: LoadedVolume) -> VolumeResponse:
        import SimpleITK as sitk

        volume_id = uuid.uuid4().hex[:16]
        target = self.volume_dir(volume_id)
        target.mkdir(parents=True, exist_ok=True)

        sitk.WriteImage(loaded.original_image, str(target / "original.nii.gz"), True)
        sitk.WriteImage(loaded.model_image, str(target / "model_ras.nii.gz"), True)

        ct_ras = np.asarray(image_array_zyx(loaded.model_image, copy=True))
        np.save(target / "ct_ras.npy", ct_ras)

        shape_zyx = (int(ct_ras.shape[0]), int(ct_ras.shape[1]), int(ct_ras.shape[2]))
        meta_payload = {
            "volume_id": volume_id,
            "case_id": loaded.case_id,
            "shape_zyx": list(shape_zyx),
            "metadata": asdict(loaded.metadata),
            "warnings": list(loaded.warnings),
        }
        (target / "meta.json").write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

        return VolumeResponse(
            volume_id=volume_id,
            case_id=loaded.case_id,
            shape_zyx=shape_zyx,
            metadata=VolumeMetadataOut(**asdict(loaded.metadata)),
            warnings=list(loaded.warnings),
        )

    def get_volume_meta(self, volume_id: str) -> VolumeResponse:
        meta_path = self.volume_dir(volume_id) / "meta.json"
        if not meta_path.is_file():
            raise VolumeNotFoundError(f"Volume '{volume_id}' not found")
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        return VolumeResponse(
            volume_id=payload["volume_id"],
            case_id=payload["case_id"],
            shape_zyx=tuple(payload["shape_zyx"]),
            metadata=VolumeMetadataOut(**payload["metadata"]),
            warnings=payload.get("warnings", []),
        )

    def _get_mmap(self, key: str, path: Path) -> np.ndarray:
        if not path.is_file():
            raise FileNotFoundError(str(path))
        with self._lock:
            cached = self._array_cache.get(key)
            if cached is not None:
                self._array_cache.move_to_end(key)
                return cached
            array = np.load(path, mmap_mode="r")
            self._array_cache[key] = array
            while len(self._array_cache) > self.settings.max_slice_cache_items * 2:
                self._array_cache.popitem(last=False)
            return array

    def render_slice_png(
        self,
        volume_id: str,
        plane: Plane,
        index: int,
        *,
        window_low: float | None = None,
        window_high: float | None = None,
        job_id: str | None = None,
        opacity: float = 0.55,
    ) -> bytes:
        ct_path = self.volume_dir(volume_id) / "ct_ras.npy"
        if not ct_path.is_file():
            raise VolumeNotFoundError(f"Volume '{volume_id}' not found")
        ct = self._get_mmap(f"vol:{volume_id}", ct_path)
        nz, ny, nx = ct.shape

        z = int(np.clip(index if plane == "axial" else nz // 2, 0, nz - 1))
        y = int(np.clip(index if plane == "coronal" else ny // 2, 0, ny - 1))
        x = int(np.clip(index if plane == "sagittal" else nx // 2, 0, nx - 1))

        plane_idx = {"axial": 0, "coronal": 1, "sagittal": 2}[plane]
        ct_slice = radiological_mpr_slices(ct, z, y, x)[plane_idx].image

        mask_slice = None
        if job_id:
            mask_path = self.job_dir(job_id) / "mask_ras.npy"
            if mask_path.is_file():
                mask = self._get_mmap(f"mask:{job_id}", mask_path)
                if mask.shape == ct.shape:
                    mask_slice = radiological_mpr_slices(mask, z, y, x)[plane_idx].image

        intensity_window = (
            (float(window_low), float(window_high))
            if window_low is not None and window_high is not None
            else None
        )
        rgb = overlay_slice(ct_slice, mask_slice, opacity=float(np.clip(opacity, 0.0, 1.0)), intensity_window=intensity_window)

        image = Image.fromarray(rgb, mode="RGB")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", compress_level=1)
        return buffer.getvalue()

    def read_surface_manifest(self, job_id: str) -> dict:
        manifest_path = self.job_dir(job_id) / "surfaces_manifest.json"
        if not manifest_path.is_file():
            raise JobArtifactNotFoundError(f"3D surfaces for job '{job_id}' are not available yet")
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    def surface_binary_path(self, job_id: str) -> Path:
        bin_path = self.job_dir(job_id) / "surfaces.bin"
        if not bin_path.is_file():
            raise JobArtifactNotFoundError(f"3D surface binary for job '{job_id}' is not available")
        return bin_path

    def artifact_path(self, job_id: str, artifact: Literal["mask", "video", "legend"]) -> Path:
        mapping = {
            "mask": "mask.nii.gz",
            "video": "turntable.mp4",
            "legend": "labels.csv",
        }
        path = self.job_dir(job_id) / mapping[artifact]
        if not path.is_file():
            raise JobArtifactNotFoundError(f"Artifact '{artifact}' for job '{job_id}' is not available")
        return path
