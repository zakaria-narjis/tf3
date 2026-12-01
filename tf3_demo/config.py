from __future__ import annotations

import os
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _patch_batch_size_from_environment() -> int:
    raw = os.environ.get("TF3_PATCH_BATCH_SIZE", "4")
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError("TF3_PATCH_BATCH_SIZE must be a positive integer") from exc
    if value < 1:
        raise ValueError("TF3_PATCH_BATCH_SIZE must be a positive integer")
    return value


def _logit_chunk_size_from_environment() -> int:
    raw = os.environ.get("TF3_LOGIT_CHUNK_SIZE", "8")
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError("TF3_LOGIT_CHUNK_SIZE must be a positive integer") from exc
    if value < 1:
        raise ValueError("TF3_LOGIT_CHUNK_SIZE must be a positive integer")
    return value


def _sample_images_dir_from_environment() -> Path:
    return Path(
        os.environ.get(
            "TF3_SAMPLE_IMAGES_DIR",
            "/scratch/narjis/ToothFairy3/imagesTr",
        )
    ).expanduser()


@dataclass(frozen=True)
class DemoConfig:
    """Runtime settings shared by the command-line helpers and Streamlit app."""

    runtime_root: Path = PROJECT_ROOT / ".runtime"
    totalseg_home: Path = PROJECT_ROOT / ".runtime/totalsegmentator"
    totalseg_model_dir: Path = (
        PROJECT_ROOT
        / ".runtime/totalsegmentator/nnunet/results/Dataset113_ToothFairy3"
        / "nnUNetTrainer_onlyMirror01__nnUNetPlans__3d_lowres_high"
    )
    min_vram_gib: float = 8.0
    recommended_vram_gib: float = 16.0
    patch_batch_size: int = field(default_factory=_patch_batch_size_from_environment)
    logit_chunk_size: int = field(default_factory=_logit_chunk_size_from_environment)
    sample_images_dir: Path = field(default_factory=_sample_images_dir_from_environment)
    max_archive_members: int = 5000
    max_uncompressed_bytes: int = 4 * 1024**3
    max_zip_compression_ratio: float = 200.0
    max_volume_voxels: int = 512 * 768 * 768
    render_frames: int = 72
    render_width: int = 1280
    render_height: int = 720
    render_fps: int = 24
    max_render_dimension: int = 256
    max_render_faces: int = 600_000
    max_interactive_dimension: int = 176
    max_interactive_faces: int = 180_000

    def ensure_runtime_dirs(self) -> None:
        for folder in (
            self.runtime_root,
            self.runtime_root / "nnUNet_raw",
            self.runtime_root / "nnUNet_preprocessed",
            self.runtime_root / "nnUNet_results",
            self.totalseg_home / "nnunet/results",
            self.runtime_root / "matplotlib",
        ):
            folder.mkdir(parents=True, exist_ok=True)
