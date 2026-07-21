from __future__ import annotations

import gc
import csv
import io
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from .config import DemoConfig
from .io import (
    LoadedVolume,
    image_to_nifti_bytes,
    reorient_to_ras,
    restore_mask_to_original,
    segmentation_image_from_array,
)
from .labels import detected_label_info, remap_totalseg_to_challenge


@dataclass(frozen=True)
class LabelStatistics:
    value: int
    name: str
    voxels: int
    volume_mm3: float
    color: str


@dataclass
class SegmentationResult:
    mask_image: object
    mask_ras_image: object
    mask_nifti_bytes: bytes
    video_mp4_bytes: bytes
    labels: list[LabelStatistics]
    timings_seconds: dict[str, float]
    peak_vram_mib: float
    patch_batch_size: int
    logit_resample_device: str
    logit_chunk_size: int
    checkpoint_sha256: str


def friendly_error_message(error: Exception) -> str:
    message = str(error)
    if "out of memory" in message.lower():
        return "GPU out of memory during ToothFairy3 inference. Close other GPU jobs or use a GPU with more VRAM."
    return message


def label_legend_csv(labels: list[LabelStatistics]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(("label", "structure", "color", "voxels", "volume_mm3"))
    for item in labels:
        writer.writerow((item.value, item.name, item.color, item.voxels, f"{item.volume_mm3:.3f}"))
    return buffer.getvalue().encode("utf-8")


@lru_cache(maxsize=1)
def _cached_predictor(
    totalseg_model_dir: str,
    min_vram_gib: float,
    patch_batch_size: int,
    logit_chunk_size: int,
) -> tuple[Any, str]:
    from dataclasses import replace

    base = DemoConfig()
    config = replace(
        base,
        totalseg_model_dir=base.totalseg_model_dir.__class__(totalseg_model_dir),
        min_vram_gib=min_vram_gib,
        patch_batch_size=patch_batch_size,
        logit_chunk_size=logit_chunk_size,
    )
    from .totalseg import build_totalseg_predictor

    return build_totalseg_predictor(config)


def get_cached_predictor(config: DemoConfig | None = None) -> tuple[Any, str]:
    config = DemoConfig() if config is None else config
    return _cached_predictor(
        str(config.totalseg_model_dir),
        config.min_vram_gib,
        config.patch_batch_size,
        config.logit_chunk_size,
    )


def _label_statistics(mask_image: object) -> list[LabelStatistics]:
    from .io import image_array_zyx

    mask = np.asarray(image_array_zyx(mask_image))
    voxel_volume = float(np.prod(mask_image.GetSpacing()))
    statistics: list[LabelStatistics] = []
    for info in detected_label_info(mask):
        voxels = int(np.count_nonzero(mask == info.value))
        statistics.append(
            LabelStatistics(
                value=info.value,
                name=info.name,
                voxels=voxels,
                volume_mm3=voxels * voxel_volume,
                color=info.hex_color,
            )
        )
    return statistics


def segment_loaded_volume(
    volume: LoadedVolume,
    *,
    config: DemoConfig | None = None,
    predictor: Any | None = None,
    checkpoint_sha256: str | None = None,
    render_video: bool = True,
) -> SegmentationResult:
    config = DemoConfig() if config is None else config
    if predictor is None:
        predictor, checkpoint_sha256 = get_cached_predictor(config)
    checkpoint_sha256 = checkpoint_sha256 or "injected-test-predictor"

    import torch

    from .predictor import predict_sitk_image

    timings: dict[str, float] = {}
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    internal_prediction = predict_sitk_image(predictor, volume.model_image)
    timings["inference"] = time.perf_counter() - started
    for stage, seconds in getattr(predictor, "last_stage_timings", {}).items():
        timings[f"nnunet_{stage}"] = float(seconds)

    started = time.perf_counter()
    challenge_prediction = remap_totalseg_to_challenge(internal_prediction)
    mask_ras = segmentation_image_from_array(challenge_prediction, volume.model_image)
    mask_original = restore_mask_to_original(mask_ras, volume.original_image)
    mask_bytes = image_to_nifti_bytes(mask_original)
    timings["label_remap_and_export"] = time.perf_counter() - started

    video = b""
    if render_video:
        from .render import render_turntable

        started = time.perf_counter()
        video = render_turntable(mask_ras, config)
        timings["render"] = time.perf_counter() - started

    peak_vram = float(torch.cuda.max_memory_allocated() / 1024**2) if cuda_available else 0.0
    labels = _label_statistics(mask_original)
    del internal_prediction, challenge_prediction
    gc.collect()
    if cuda_available:
        torch.cuda.empty_cache()
    return SegmentationResult(
        mask_image=mask_original,
        mask_ras_image=mask_ras,
        mask_nifti_bytes=mask_bytes,
        video_mp4_bytes=video,
        labels=labels,
        timings_seconds=timings,
        peak_vram_mib=peak_vram,
        patch_batch_size=int(getattr(predictor, "last_patch_batch_size", 1)),
        logit_resample_device=str(getattr(predictor, "last_logit_resample_device", "cpu")),
        logit_chunk_size=int(getattr(predictor, "last_logit_chunk_size", 0)),
        checkpoint_sha256=checkpoint_sha256,
    )


def segment_volume(
    image: object,
    *,
    config: DemoConfig | None = None,
    render_video: bool = True,
) -> SegmentationResult:
    """Segment an in-memory SimpleITK image and preserve its original geometry."""

    from .io import LoadedVolume, _validate_and_describe

    config = DemoConfig() if config is None else config
    metadata, warnings = _validate_and_describe(image, "SimpleITK image", config)
    loaded = LoadedVolume(
        case_id="cbct_case",
        original_image=image,
        model_image=reorient_to_ras(image),
        metadata=metadata,
        warnings=warnings,
    )
    return segment_loaded_volume(loaded, config=config, render_video=render_video)
