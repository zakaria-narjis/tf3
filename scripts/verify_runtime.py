#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tf3_demo.config import DemoConfig


def check_toolchain() -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is unavailable in the active environment")
    ffmpeg_result = subprocess.run(
        [ffmpeg, "-version"],
        check=True,
        capture_output=True,
        text=True,
    )
    version_line = ffmpeg_result.stdout.splitlines()[0]
    print(f"[ok] {version_line}")


def check_imports() -> None:
    modules = (
        "torch",
        "nnunetv2",
        "totalsegmentator",
        "SimpleITK",
        "pydicom",
        "streamlit",
        "plotly",
        "pyvista",
        "imageio",
    )
    for name in modules:
        module = importlib.import_module(name)
        version = getattr(module, "__version__", "installed")
        print(f"[ok] import {name}: {version}")


def check_cuda(config: DemoConfig, allow_unavailable: bool) -> bool:
    import torch

    print(f"[ok] PyTorch: {torch.__version__}; built for CUDA {torch.version.cuda}")
    if torch.__version__.split("+")[0] != "2.5.1" or torch.version.cuda != "12.4":
        raise RuntimeError(
            "Expected PyTorch 2.5.1 built for CUDA 12.4. "
            "A pip dependency may have replaced the pinned Conda build."
        )
    if not torch.cuda.is_available():
        message = "[gate] CUDA is unavailable; the host NVIDIA driver must be fixed"
        if allow_unavailable:
            print(message)
            return False
        raise RuntimeError(message)
    properties = torch.cuda.get_device_properties(0)
    total_gib = properties.total_memory / 1024**3
    print(f"[ok] GPU: {properties.name}; {total_gib:.1f} GiB VRAM")
    if total_gib < config.min_vram_gib:
        raise RuntimeError(
            f"GPU VRAM is below the required {config.min_vram_gib:.0f} GiB ({total_gib:.1f} GiB found)"
        )
    model = torch.nn.Conv3d(1, 2, kernel_size=3, padding=1).cuda().eval()
    sample = torch.randn(1, 1, 4, 4, 4, device="cuda")
    with torch.inference_mode():
        output = model(sample)
    if output.shape != (1, 2, 4, 4, 4) or not torch.isfinite(output).all():
        raise RuntimeError("PyTorch CUDA smoke test returned an invalid tensor")
    print("[ok] PyTorch CUDA convolution")
    from tf3_demo.gpu_resample import chunked_trilinear_argmax

    logits = torch.randn(5, 2, 3, 4, device="cuda", dtype=torch.float16)
    segmentation = chunked_trilinear_argmax(logits, (4, 6, 8), chunk_size=2)
    if segmentation.shape != (4, 6, 8) or segmentation.device.type != "cuda":
        raise RuntimeError("CUDA logit-resampling smoke test returned an invalid segmentation")
    print("[ok] CUDA chunked logit resampling")
    return True


def check_headless_rendering(config: DemoConfig) -> None:
    import pyvista as pv

    plotter = pv.Plotter(off_screen=True, window_size=(128, 128))
    plotter.add_mesh(pv.Sphere(theta_resolution=12, phi_resolution=12), color="#35B6A8")
    frame = plotter.screenshot(return_img=True)
    plotter.close()
    if frame is None or frame.shape[:2] != (128, 128):
        raise RuntimeError("Headless VTK rendering did not produce the expected frame")
    print("[ok] headless VTK rendering")


def check_h264(config: DemoConfig) -> None:
    import imageio.v2 as imageio

    with tempfile.TemporaryDirectory(prefix="tf3_video_check_") as directory:
        output = Path(directory) / "smoke.mp4"
        with imageio.get_writer(
            output,
            format="FFMPEG",
            mode="I",
            fps=2,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=16,
        ) as writer:
            writer.append_data(np.zeros((64, 64, 3), dtype=np.uint8))
            writer.append_data(np.full((64, 64, 3), 64, dtype=np.uint8))
        if not output.is_file() or output.stat().st_size < 100:
            raise RuntimeError("H.264 smoke video was not created")
    print("[ok] H.264 encoding")


def check_checkpoint(config: DemoConfig) -> None:
    from tf3_demo.totalseg import validate_totalseg_model

    info = validate_totalseg_model(config)
    print(
        f"[ok] released ToothFairy3 checkpoint: {info.checkpoint_sha256}; "
        f"{info.labels} labels; {info.training_cases} training cases"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the ToothFairy3 demo runtime.")
    parser.add_argument(
        "--allow-unavailable-cuda",
        action="store_true",
        help="report the CUDA gate without failing (used during environment setup)",
    )
    args = parser.parse_args()
    config = DemoConfig()
    try:
        check_imports()
        check_toolchain()
        check_cuda(config, args.allow_unavailable_cuda)
        check_headless_rendering(config)
        check_h264(config)
        check_checkpoint(config)
    except Exception as exc:
        print(f"[failed] {exc}", file=sys.stderr)
        return 1
    print("Runtime verification completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
