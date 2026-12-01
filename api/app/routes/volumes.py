from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import Response

from tf3_demo.config import DemoConfig
from tf3_demo.io import VolumeInputError, load_nifti_volume, load_uploaded_volume

from ..schemas import SampleItem, SampleLoadRequest, VolumeResponse
from ..storage import Plane, VolumeNotFoundError
from ..tasks import BUILT_IN_SAMPLES

router = APIRouter(prefix="/api", tags=["volumes"])


def _resolve_samples(sample_dir: Path) -> dict[str, tuple[dict[str, str], Path]]:
    found: dict[str, tuple[dict[str, str], Path]] = {}
    for entry in BUILT_IN_SAMPLES:
        candidate = sample_dir / entry["filename"]
        if candidate.is_file():
            found[entry["id"]] = (entry, candidate)
    return found


@router.get("/samples", response_model=list[SampleItem])
def list_samples(request: Request) -> list[SampleItem]:
    settings = request.app.state.settings
    samples = _resolve_samples(settings.sample_images_dir)
    result: list[SampleItem] = []
    for sample_id, (entry, path) in samples.items():
        size_mb = round(path.stat().st_size / (1024 * 1024), 1)
        result.append(
            SampleItem(
                id=sample_id,
                label=entry["label"],
                description=entry["description"],
                filename=entry["filename"],
                size_mb=size_mb,
            )
        )
    return result


@router.post("/volumes/upload", response_model=VolumeResponse)
async def upload_volume(request: Request, file: UploadFile = File(...)) -> VolumeResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a filename")
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    try:
        loaded = load_uploaded_volume(file.filename, raw_bytes, DemoConfig())
    except VolumeInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read CBCT volume: {exc}") from exc

    storage = request.app.state.storage
    return storage.save_loaded_volume(loaded)


@router.post("/volumes/sample", response_model=VolumeResponse)
def load_sample(request: Request, body: SampleLoadRequest) -> VolumeResponse:
    settings = request.app.state.settings
    samples = _resolve_samples(settings.sample_images_dir)
    if body.sample_id not in samples:
        raise HTTPException(status_code=404, detail=f"Built-in sample '{body.sample_id}' is not available")
    _, path = samples[body.sample_id]
    try:
        loaded = load_nifti_volume(path, DemoConfig())
    except VolumeInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load sample volume: {exc}") from exc

    storage = request.app.state.storage
    return storage.save_loaded_volume(loaded)


@router.get("/volumes/{volume_id}", response_model=VolumeResponse)
def get_volume(request: Request, volume_id: str) -> VolumeResponse:
    storage = request.app.state.storage
    try:
        return storage.get_volume_meta(volume_id)
    except VolumeNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/volumes/{volume_id}/slice")
def get_volume_slice(
    request: Request,
    volume_id: str,
    plane: Plane = Query("axial"),
    index: int = Query(0, ge=0),
    window_low: float | None = Query(None),
    window_high: float | None = Query(None),
    job_id: str | None = Query(None),
    opacity: float = Query(0.55, ge=0.0, le=1.0),
) -> Response:
    storage = request.app.state.storage
    try:
        png_bytes = storage.render_slice_png(
            volume_id,
            plane,
            index,
            window_low=window_low,
            window_high=window_high,
            job_id=job_id,
            opacity=opacity,
        )
    except VolumeNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )
