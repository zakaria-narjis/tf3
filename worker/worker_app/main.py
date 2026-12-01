from __future__ import annotations

import json
import os
import signal
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import redis

from tf3_demo.config import DemoConfig
from tf3_demo.totalseg import configure_runtime_environment, validate_totalseg_model

from .runner import execute_dental_job

JOBS_QUEUE_KEY = "tf3:jobs:queue"
WORKER_STATUS_KEY = "tf3:worker:status"


def _probe_worker_status(config: DemoConfig) -> dict:
    status: dict = {
        "online": True,
        "cuda_available": False,
        "gpu_name": None,
        "vram_gib": None,
        "min_vram_gib": config.min_vram_gib,
        "model_ready": False,
        "checkpoint_sha256": None,
        "error": None,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            status["cuda_available"] = True
            status["gpu_name"] = props.name
            status["vram_gib"] = round(props.total_memory / 1024**3, 1)
        else:
            status["error"] = "CUDA is unavailable in worker container."
    except Exception as exc:
        status["error"] = f"CUDA inspection failed: {exc}"

    try:
        info = validate_totalseg_model(config)
        status["model_ready"] = True
        status["checkpoint_sha256"] = info.checkpoint_sha256
    except Exception as exc:
        if not status["error"]:
            status["error"] = str(exc)

    return status


def main() -> None:
    redis_url = os.environ.get("REDIS_URL", "redis://redis:6379/0")
    shared_data_dir = Path(os.environ.get("SHARED_DATA_DIR", "/data"))
    config = DemoConfig()
    configure_runtime_environment(config)

    client = redis.Redis.from_url(redis_url, decode_responses=True)
    stop_event = threading.Event()

    def _handle_signal(signum, _frame) -> None:
        print(f"[worker] Received signal {signum}; shutting down gracefully…", flush=True)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    # Probe once at startup, then keep refreshing heartbeat in background.
    cached_probe = _probe_worker_status(config)
    print(f"[worker] Startup probe: {json.dumps(cached_probe)}", flush=True)

    def _heartbeat_loop() -> None:
        nonlocal cached_probe
        tick = 0
        while not stop_event.is_set():
            try:
                if tick % 12 == 0:
                    cached_probe = _probe_worker_status(config)
                cached_probe["updated_at"] = datetime.now(timezone.utc).isoformat()
                client.set(WORKER_STATUS_KEY, json.dumps(cached_probe), ex=20)
            except Exception as exc:
                print(f"[worker] Heartbeat error: {exc}", flush=True)
            tick += 1
            stop_event.wait(5.0)

    heartbeat_thread = threading.Thread(target=_heartbeat_loop, daemon=True)
    heartbeat_thread.start()

    print(f"[worker] Listening on Redis queue '{JOBS_QUEUE_KEY}' ({redis_url})…", flush=True)
    while not stop_event.is_set():
        try:
            item = client.blpop(JOBS_QUEUE_KEY, timeout=2)
        except Exception as exc:
            print(f"[worker] Redis connection error: {exc}; retrying in 2s…", flush=True)
            time.sleep(2.0)
            continue

        if item is None:
            continue
        _, raw_payload = item
        try:
            payload = json.loads(raw_payload)
        except json.JSONDecodeError as exc:
            print(f"[worker] Malformed job payload: {exc}", flush=True)
            continue

        execute_dental_job(
            payload,
            redis_client=client,
            shared_data_dir=shared_data_dir,
            config=config,
        )

    print("[worker] Stopped cleanly.", flush=True)


if __name__ == "__main__":
    main()
