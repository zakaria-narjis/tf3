from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, AsyncIterator

import redis
import redis.asyncio as aioredis

from .config import ApiSettings
from .schemas import JobResponse, LogEntry, LogLevel, WorkerStatus
from .tasks import initial_phases_for_task

JOBS_QUEUE_KEY = "tf3:jobs:queue"
WORKER_STATUS_KEY = "tf3:worker:status"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def job_state_key(job_id: str) -> str:
    return f"tf3:job:{job_id}:state"


def job_logs_key(job_id: str) -> str:
    return f"tf3:job:{job_id}:logs"


def job_events_channel(job_id: str) -> str:
    return f"tf3:job:{job_id}:events"


class JobBroker:
    """Redis-backed queue, state store, and real-time SSE event bus."""

    def __init__(self, settings: ApiSettings, client: redis.Redis | None = None) -> None:
        self.settings = settings
        self.redis = client or redis.Redis.from_url(settings.redis_url, decode_responses=True)

    def ping(self) -> bool:
        try:
            return bool(self.redis.ping())
        except Exception:
            return False

    def get_worker_status(self) -> WorkerStatus:
        try:
            raw = self.redis.get(WORKER_STATUS_KEY)
            if not raw:
                return WorkerStatus(online=False)
            return WorkerStatus(**json.loads(raw))
        except Exception as exc:
            return WorkerStatus(online=False, error=str(exc))

    def create_job(
        self,
        *,
        task_id: str,
        volume_id: str,
        case_id: str,
        render_video: bool = True,
    ) -> JobResponse:
        job_id = uuid.uuid4().hex[:16]
        now = utc_now_iso()
        phases = initial_phases_for_task(task_id, ingestion_completed=True)
        job = JobResponse(
            job_id=job_id,
            task_id=task_id,
            volume_id=volume_id,
            case_id=case_id,
            status="queued",
            created_at=now,
            updated_at=now,
            phases=phases,
        )
        self.redis.set(job_state_key(job_id), job.model_dump_json(), ex=86400 * 7)
        self.append_log(
            job_id,
            level="phase",
            source="api",
            phase="ingestion",
            message=f"Volume '{case_id}' validated in RAS space. Queued Dental segmentation job {job_id}.",
        )
        payload = json.dumps(
            {
                "job_id": job_id,
                "task_id": task_id,
                "volume_id": volume_id,
                "case_id": case_id,
                "render_video": render_video,
            }
        )
        self.redis.rpush(JOBS_QUEUE_KEY, payload)
        return job

    def get_job(self, job_id: str) -> JobResponse | None:
        raw = self.redis.get(job_state_key(job_id))
        if not raw:
            return None
        return JobResponse(**json.loads(raw))

    def get_logs(self, job_id: str) -> list[LogEntry]:
        entries = self.redis.lrange(job_logs_key(job_id), 0, -1)
        return [LogEntry(**json.loads(item)) for item in entries]

    def append_log(
        self,
        job_id: str,
        *,
        level: LogLevel,
        source: str,
        message: str,
        phase: str | None = None,
    ) -> LogEntry:
        entry = LogEntry(
            timestamp=utc_now_iso(),
            level=level,
            source=source,
            phase=phase,
            message=message,
        )
        raw = entry.model_dump_json()
        self.redis.rpush(job_logs_key(job_id), raw)
        self.redis.expire(job_logs_key(job_id), 86400 * 7)
        self.redis.publish(
            job_events_channel(job_id),
            json.dumps({"type": "log", "data": entry.model_dump()}),
        )
        return entry

    async def stream_job_events(self, job_id: str) -> AsyncIterator[str]:
        """Yield SSE-formatted snapshots, historical logs, and live Redis Pub/Sub updates."""
        async_client = aioredis.from_url(self.settings.redis_url, decode_responses=True)
        pubsub = async_client.pubsub()
        channel = job_events_channel(job_id)
        try:
            await pubsub.subscribe(channel)

            # Send initial state snapshot + existing logs so clients always sync cleanly.
            raw_state = await async_client.get(job_state_key(job_id))
            if raw_state:
                state_obj = json.loads(raw_state)
                yield f"event: state\ndata: {json.dumps(state_obj)}\n\n"
                existing_logs = await async_client.lrange(job_logs_key(job_id), 0, -1)
                for raw_log in existing_logs:
                    yield f"event: log\ndata: {raw_log}\n\n"
                if state_obj.get("status") in ("completed", "failed"):
                    yield f"event: done\ndata: {json.dumps(state_obj)}\n\n"
                    return

            while True:
                message = await pubsub.get_message(ignore_subscribe_messages=True, timeout=15.0)
                if message is None:
                    # Keep-alive comment so proxies never close idle SSE streams.
                    yield ": keepalive\n\n"
                    continue
                if message.get("type") != "message":
                    continue
                try:
                    event = json.loads(message["data"])
                except json.JSONDecodeError:
                    continue
                event_type = event.get("type", "message")
                data = event.get("data", {})
                yield f"event: {event_type}\ndata: {json.dumps(data)}\n\n"
                if event_type == "done":
                    return
        finally:
            try:
                await pubsub.unsubscribe(channel)
                await pubsub.close()
                await async_client.aclose()
            except Exception:
                pass
