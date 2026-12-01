from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse

from tf3_demo.io import output_filenames

from ..schemas import CreateJobRequest, JobResponse, LogEntry
from ..storage import JobArtifactNotFoundError, VolumeNotFoundError
from ..tasks import get_task

router = APIRouter(prefix="/api", tags=["jobs"])


@router.post("/jobs", response_model=JobResponse)
def create_job(request: Request, body: CreateJobRequest) -> JobResponse:
    task = get_task(body.task_id)
    if task is None or not task.available:
        raise HTTPException(status_code=400, detail=f"Segmentation task '{body.task_id}' is not available")

    storage = request.app.state.storage
    try:
        volume = storage.get_volume_meta(body.volume_id)
    except VolumeNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    broker = request.app.state.broker
    if not broker.ping():
        raise HTTPException(status_code=503, detail="Job queue (Redis) is currently unavailable")

    return broker.create_job(
        task_id=body.task_id,
        volume_id=body.volume_id,
        case_id=volume.case_id,
        render_video=body.render_video,
    )


@router.get("/jobs/{job_id}", response_model=JobResponse)
def get_job(request: Request, job_id: str) -> JobResponse:
    broker = request.app.state.broker
    job = broker.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return job


@router.get("/jobs/{job_id}/logs", response_model=list[LogEntry])
def get_job_logs(request: Request, job_id: str) -> list[LogEntry]:
    broker = request.app.state.broker
    if broker.get_job(job_id) is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return broker.get_logs(job_id)


@router.get("/jobs/{job_id}/events")
async def stream_job_events(request: Request, job_id: str) -> StreamingResponse:
    broker = request.app.state.broker
    if broker.get_job(job_id) is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return StreamingResponse(
        broker.stream_job_events(job_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/jobs/{job_id}/surfaces")
def get_job_surfaces(request: Request, job_id: str) -> dict:
    storage = request.app.state.storage
    try:
        return storage.read_surface_manifest(job_id)
    except JobArtifactNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/jobs/{job_id}/surfaces.bin")
def get_job_surfaces_binary(request: Request, job_id: str) -> FileResponse:
    storage = request.app.state.storage
    try:
        path = storage.surface_binary_path(job_id)
    except JobArtifactNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(path, media_type="application/octet-stream")


@router.get("/jobs/{job_id}/download/{artifact}")
def download_artifact(
    request: Request,
    job_id: str,
    artifact: Literal["mask", "video", "legend"],
) -> FileResponse:
    broker = request.app.state.broker
    job = broker.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")

    storage = request.app.state.storage
    try:
        path = storage.artifact_path(job_id, artifact)
    except JobArtifactNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    names = output_filenames(job.case_id)
    media_types = {
        "mask": "application/gzip",
        "video": "video/mp4",
        "legend": "text/csv",
    }
    return FileResponse(
        path,
        media_type=media_types[artifact],
        filename=names[artifact],
    )
