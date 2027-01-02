# -*- coding: utf-8 -*-
"""Background job executor with cancellation and SSE event broadcasting."""

from __future__ import annotations

import queue
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable


class EventBus:
    """Thread-safe fan-out bus feeding Server-Sent Events (/api/events)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._subscribers: list[queue.Queue] = []

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=256)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def publish(self, event_type: str, payload: dict[str, Any]) -> None:
        msg = {"type": event_type, "timestamp": time.time(), "data": payload}
        with self._lock:
            dead = []
            for q in self._subscribers:
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self._subscribers.remove(q)


@dataclass
class JobRecord:
    id: str
    kind: str
    tab_id: str | None
    status: str = "pending"  # pending | running | completed | failed | cancelled
    progress: float = 0.0
    message: str = ""
    result: Any = None
    error: str | None = None
    logs: list[str] = field(default_factory=list)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "tab_id": self.tab_id,
            "status": self.status,
            "progress": self.progress,
            "message": self.message,
            "error": self.error,
            "logs": self.logs[-50:],
            "created_at": self.created_at,
            "finished_at": self.finished_at,
        }


class JobManager:
    """Runs heavy analyses and DFT calculations off the HTTP request thread."""

    def __init__(
        self,
        event_bus: EventBus,
        max_workers: int = 2,
        on_job_failed: Callable[[JobRecord], None] | None = None,
    ):
        self.events = event_bus
        self.on_job_failed = on_job_failed
        self._pool = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="bk-job"
        )
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}

    def submit(
        self,
        kind: str,
        fn: Callable[[Callable[[float, str], None], threading.Event], Any],
        tab_id: str | None = None,
    ) -> JobRecord:
        job = JobRecord(id=uuid.uuid4().hex[:12], kind=kind, tab_id=tab_id)
        with self._lock:
            self._jobs[job.id] = job
        self.events.publish("job", job.to_dict())

        def _report(progress: float, message: str = "", extra: dict | None = None):
            job.progress = max(0.0, min(1.0, float(progress)))
            if message:
                job.message = message
                job.logs.append(message)
                if len(job.logs) > 500:
                    job.logs = job.logs[-500:]
            payload = job.to_dict()
            if extra:
                payload.update(extra)
            self.events.publish("job", payload)

        def _run():
            if job.cancel_event.is_set():
                job.status = "cancelled"
                job.finished_at = time.time()
                self.events.publish("job", job.to_dict())
                return
            job.status = "running"
            self.events.publish("job", job.to_dict())
            try:
                result = fn(_report, job.cancel_event)
                if job.cancel_event.is_set():
                    job.status = "cancelled"
                else:
                    job.status = "completed"
                    job.progress = 1.0
                    job.result = result
            except Exception as exc:
                job.status = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
                job.logs.append(traceback.format_exc())
            finally:
                if job.status == "failed" and self.on_job_failed is not None:
                    try:
                        self.on_job_failed(job)
                    except Exception:
                        pass
                job.finished_at = time.time()
                self.events.publish("job", job.to_dict())

        self._pool.submit(_run)
        return job

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            job.cancel_event.set()
            if job.status == "pending":
                job.status = "cancelled"
                job.finished_at = time.time()
                self.events.publish("job", job.to_dict())
            return True

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [j.to_dict() for j in self._jobs.values()]

    def shutdown(self) -> None:
        with self._lock:
            for j in self._jobs.values():
                j.cancel_event.set()
        self._pool.shutdown(wait=False, cancel_futures=True)
