from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Any

import numpy as np

from .config import DemoConfig


class CheckpointError(RuntimeError):
    pass


class RuntimePrerequisiteError(RuntimeError):
    pass


INFERENCE_LOCK = threading.Lock()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_cuda_runtime(config: DemoConfig) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimePrerequisiteError(
            "CUDA is unavailable. Fix the NVIDIA host driver before running ToothFairy3 inference."
        )
    properties = torch.cuda.get_device_properties(0)
    total_gib = float(properties.total_memory / 1024**3)
    if total_gib < config.min_vram_gib:
        raise RuntimePrerequisiteError(
            f"GPU {properties.name} has {total_gib:.1f} GiB VRAM; "
            f"at least {config.min_vram_gib:.0f} GiB is required."
        )
    return {
        "device": properties.name,
        "total_vram_gib": total_gib,
        "recommended_vram": total_gib >= config.recommended_vram_gib,
    }


def predict_sitk_image(predictor: Any, image: object) -> np.ndarray:
    """Run the released nnU-Net predictor on an in-memory SimpleITK volume."""

    import SimpleITK as sitk

    array = sitk.GetArrayFromImage(image)
    if array.ndim != 3:
        raise ValueError(f"Expected one 3D SimpleITK image, got an array with {array.ndim} dimensions")
    array = np.asarray(array[None], dtype=np.float32)
    properties = {
        "sitk_stuff": {
            "spacing": tuple(image.GetSpacing()),
            "origin": tuple(image.GetOrigin()),
            "direction": tuple(image.GetDirection()),
        },
        # nnU-Net arrays are z-y-x while SimpleITK geometry is x-y-z.
        "spacing": list(np.abs(np.asarray(image.GetSpacing(), dtype=float)[::-1])),
    }
    with INFERENCE_LOCK:
        if hasattr(predictor, "predict_array"):
            # Lightweight injected predictors used by tests and integrations.
            return predictor.predict_array(array, properties)
        if hasattr(predictor, "predict_single_npy_array"):
            return predictor.predict_single_npy_array(array, properties)
        raise TypeError("The configured predictor does not expose a supported array inference method")
