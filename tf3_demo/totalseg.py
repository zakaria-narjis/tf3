from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import DemoConfig
from .predictor import CheckpointError, ensure_cuda_runtime, sha256_file


DATASET_NAME = "Dataset113_ToothFairy3"
TRAINER_CONFIGURATION = "nnUNetTrainer_onlyMirror01__nnUNetPlans__3d_lowres_high"
CHECKPOINT_NAME = "checkpoint_final.pth"
EXPECTED_TRAINING_CASES = 532
EXPECTED_LABELS = frozenset(range(78))
EXPECTED_MODEL_ORIENTATION = "RAS"


@dataclass(frozen=True)
class TotalSegmentatorModelInfo:
    model_dir: Path
    checkpoint_path: Path
    checkpoint_sha256: str
    labels: int
    training_cases: int


def configure_runtime_environment(config: DemoConfig) -> None:
    config.ensure_runtime_dirs()
    os.environ.setdefault("TOTALSEG_HOME_DIR", str(config.totalseg_home))
    os.environ.setdefault("MPLCONFIGDIR", str(config.runtime_root / "matplotlib"))
    os.environ.setdefault("nnUNet_raw", str(config.runtime_root / "nnUNet_raw"))
    os.environ.setdefault("nnUNet_preprocessed", str(config.runtime_root / "nnUNet_preprocessed"))
    os.environ.setdefault("nnUNet_results", str(config.runtime_root / "nnUNet_results"))


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointError(f"Invalid TotalSegmentator metadata file: {path}") from exc
    if not isinstance(value, dict):
        raise CheckpointError(f"TotalSegmentator metadata must be a JSON object: {path}")
    return value


def validate_totalseg_model(config: DemoConfig | None = None) -> TotalSegmentatorModelInfo:
    config = DemoConfig() if config is None else config
    model_dir = config.totalseg_model_dir
    checkpoint = model_dir / "fold_0" / CHECKPOINT_NAME
    dataset_json = model_dir / "dataset.json"
    plans_json = model_dir / "plans.json"
    missing = [path for path in (checkpoint, dataset_json, plans_json) if not path.is_file()]
    if missing:
        raise CheckpointError(
            "Released ToothFairy3 model is not downloaded. Run "
            "`conda run -n tf3-demo python scripts/download_totalseg_model.py`."
        )

    dataset = _read_json(dataset_json)
    plans = _read_json(plans_json)
    labels = dataset.get("labels")
    if not isinstance(labels, dict) or set(int(value) for value in labels.values()) != EXPECTED_LABELS:
        raise CheckpointError("Released ToothFairy3 metadata does not define labels 0 through 77")
    training_cases = int(dataset.get("numTraining", -1))
    if training_cases != EXPECTED_TRAINING_CASES:
        raise CheckpointError(
            f"Expected {EXPECTED_TRAINING_CASES} ToothFairy3 training cases, got {training_cases}"
        )
    configurations = plans.get("configurations", {})
    high = configurations.get("3d_lowres_high", {}) if isinstance(configurations, dict) else {}
    if high.get("inherits_from") != "3d_lowres" or high.get("spacing") != [0.5, 0.5, 0.5]:
        raise CheckpointError("Unexpected TotalSegmentator ToothFairy3 inference configuration")
    if plans.get("image_reader_writer") != "NibabelIOWithReorient":
        raise CheckpointError(
            "Expected the released model to use nnU-Net's RAS-reorienting NIfTI reader"
        )

    return TotalSegmentatorModelInfo(
        model_dir=model_dir,
        checkpoint_path=checkpoint,
        checkpoint_sha256=sha256_file(checkpoint),
        labels=len(labels),
        training_cases=training_cases,
    )


def download_totalseg_model(config: DemoConfig | None = None) -> TotalSegmentatorModelInfo:
    config = DemoConfig() if config is None else config
    configure_runtime_environment(config)
    try:
        from totalsegmentator.libs import download_pretrained_weights
    except ImportError as exc:
        raise RuntimeError("TotalSegmentator 2.11.0 is required to download the released model") from exc
    download_pretrained_weights(113)
    return validate_totalseg_model(config)


def build_totalseg_predictor(config: DemoConfig | None = None) -> tuple[Any, str]:
    config = DemoConfig() if config is None else config
    configure_runtime_environment(config)
    ensure_cuda_runtime(config)
    model = validate_totalseg_model(config)
    try:
        import torch
        from .batched_nnunet import BatchedNNUNetPredictor
    except ImportError as exc:
        raise RuntimeError("nnU-Net 2.6.2 is required for ToothFairy3 inference") from exc

    predictor = BatchedNNUNetPredictor(
        patch_batch_size=config.patch_batch_size,
        logit_resample_chunk_size=config.logit_chunk_size,
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=False,
        perform_everything_on_device=True,
        device=torch.device("cuda", 0),
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=False,
    )
    predictor.initialize_from_trained_model_folder(
        str(model.model_dir),
        use_folds=(0,),
        checkpoint_name=CHECKPOINT_NAME,
    )
    return predictor, model.checkpoint_sha256
