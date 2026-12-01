from __future__ import annotations

from .schemas import PhaseDefinition, PhaseState, TaskDefinition


DENTAL_PHASES: tuple[PhaseDefinition, ...] = (
    PhaseDefinition(
        id="ingestion",
        label="Volume Ingestion",
        short_label="Ingestion",
        description="Validate CBCT geometry, intensities, and canonicalize to RAS.",
    ),
    PhaseDefinition(
        id="model_loading",
        label="Model Loading",
        short_label="Model",
        description="Verify CUDA GPU and load the 77-class ToothFairy3 checkpoint.",
    ),
    PhaseDefinition(
        id="preprocessing",
        label="Preprocessing",
        short_label="Preprocess",
        description="0.5 mm isotropic nnU-Net resampling and intensity normalization.",
    ),
    PhaseDefinition(
        id="inference",
        label="3D Inference",
        short_label="Inference",
        description="Batched 3D nnU-Net sliding-window GPU forward passes.",
    ),
    PhaseDefinition(
        id="postprocessing",
        label="Postprocessing",
        short_label="Postprocess",
        description="Chunked GPU logit resampling, label remapping, and NIfTI export.",
    ),
    PhaseDefinition(
        id="reconstruction",
        label="3D Reconstruction",
        short_label="3D Surfaces",
        description="Extract interactive 3D anatomy meshes and render turntable MP4.",
    ),
)

TASKS: dict[str, TaskDefinition] = {
    "dental": TaskDefinition(
        id="dental",
        name="Dental",
        subtitle="ToothFairy3 · 77-Class CBCT",
        description=(
            "Automatic maxillofacial CBCT segmentation of jaws, 32 teeth, 32 pulps, "
            "inferior alveolar & incisive canals, sinuses, pharynx, and restorations."
        ),
        structure_count=77,
        available=True,
        phases=list(DENTAL_PHASES),
    ),
}

BUILT_IN_SAMPLES: tuple[dict[str, str], ...] = (
    {
        "id": "f009",
        "label": "F-009 · Broad Anatomy",
        "description": "Wide field-of-view CBCT with complete upper and lower dental arches.",
        "filename": "ToothFairy3F_009_0000.nii.gz",
    },
    {
        "id": "f020",
        "label": "F-020 · Crowns & Implant",
        "description": "Broad-field scan featuring dental restorations, crowns, and implant.",
        "filename": "ToothFairy3F_020_0000.nii.gz",
    },
    {
        "id": "f004",
        "label": "F-004 · Bridge & Wisdom Teeth",
        "description": "CBCT volume showcasing dental bridgework and third molars.",
        "filename": "ToothFairy3F_004_0000.nii.gz",
    },
)


def list_tasks() -> list[TaskDefinition]:
    return list(TASKS.values())


def get_task(task_id: str) -> TaskDefinition | None:
    return TASKS.get(task_id)


def initial_phases_for_task(task_id: str, *, ingestion_completed: bool = True) -> list[PhaseState]:
    task = TASKS[task_id]
    phases: list[PhaseState] = []
    for phase in task.phases:
        if phase.id == "ingestion" and ingestion_completed:
            phases.append(
                PhaseState(
                    **phase.model_dump(),
                    status="completed",
                    detail="CBCT volume validated in RAS space",
                )
            )
        else:
            phases.append(PhaseState(**phase.model_dump(), status="pending"))
    return phases
