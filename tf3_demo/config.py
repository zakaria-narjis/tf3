from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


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
