from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import ApiSettings, get_settings
from .queue import JobBroker
from .routes import health, jobs, volumes
from .storage import SharedStorage


def create_app(
    settings: ApiSettings | None = None,
    broker: JobBroker | None = None,
    storage: SharedStorage | None = None,
) -> FastAPI:
    active_settings = settings or get_settings()
    app = FastAPI(
        title="ToothFairy3 Segmentation API",
        version="2.0.0",
        description="Decoupled backend API for ToothFairy3 CBCT Dental Segmentation",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(active_settings.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.settings = active_settings
    app.state.storage = storage or SharedStorage(active_settings)
    app.state.broker = broker or JobBroker(active_settings)

    app.include_router(health.router)
    app.include_router(volumes.router)
    app.include_router(jobs.router)
    return app


app = create_app()
