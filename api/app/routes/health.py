from __future__ import annotations

from fastapi import APIRouter, Request

from ..schemas import HealthResponse, TaskDefinition
from ..tasks import list_tasks

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    broker = request.app.state.broker
    redis_ok = broker.ping()
    worker = broker.get_worker_status() if redis_ok else broker.get_worker_status()
    return HealthResponse(
        status="ok" if redis_ok else "degraded",
        redis_connected=redis_ok,
        worker=worker,
    )


@router.get("/tasks", response_model=list[TaskDefinition])
def tasks() -> list[TaskDefinition]:
    return list_tasks()
