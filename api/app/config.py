from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ApiSettings:
    redis_url: str = field(
        default_factory=lambda: os.environ.get("REDIS_URL", "redis://redis:6379/0")
    )
    shared_data_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("SHARED_DATA_DIR", "/data"))
    )
    sample_images_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("TF3_SAMPLE_IMAGES_DIR", "/samples")
        )
    )
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            origin.strip()
            for origin in os.environ.get(
                "CORS_ORIGINS",
                "http://localhost:3000,http://localhost:5173,http://127.0.0.1:3000,http://127.0.0.1:5173",
            ).split(",")
            if origin.strip()
        )
    )
    max_slice_cache_items: int = 4

    def ensure_dirs(self) -> None:
        (self.shared_data_dir / "volumes").mkdir(parents=True, exist_ok=True)
        (self.shared_data_dir / "jobs").mkdir(parents=True, exist_ok=True)


def get_settings() -> ApiSettings:
    settings = ApiSettings()
    settings.ensure_dirs()
    return settings
