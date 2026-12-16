"""In-memory background jobs for CrewAI Deep Check.

The twelve-agent run can take longer than a normal web request should
stay open.  The browser starts a job, receives an unguessable job id,
and polls for the one final answer.  Status is honest: queued,
running, completed, or failed.  There is no invented per-agent
progress percentage.

Jobs live only in this server process and expire after a short TTL.
That keeps the local project simple and avoids storing submitted
text in a job database.  If the server restarts, an old job id is
reported as expired/not found and the user can run Deep Check again.
For a multi-process production deployment this store would need to
move to shared storage; the local run script uses one process.
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from typing import Callable


def job_ttl_seconds() -> int:
    try:
        value = int(os.environ.get(
            "SIGNALLENS_DEEP_JOB_TTL_SECONDS", "900"))
    except ValueError:
        value = 900
    return min(max(value, 60), 86_400)


class DeepCheckJobStore:
    """Small thread-safe job store with expiry cleanup."""

    def __init__(self, ttl_seconds: int | None = None):
        self._ttl = ttl_seconds
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    @property
    def ttl_seconds(self) -> int:
        return self._ttl if self._ttl is not None else job_ttl_seconds()

    def _cleanup_locked(self, now: float) -> None:
        expired = [
            job_id for job_id, job in self._jobs.items()
            if now - job["updated_at_epoch"] > self.ttl_seconds
            and job["status"] in {"completed", "failed"}
        ]
        # A running job is never deleted underneath its worker.  If it
        # somehow runs past the TTL, it is cleaned after it finishes.
        for job_id in expired:
            del self._jobs[job_id]

    def create(self, work: Callable[[], dict],
               progress: dict | None = None) -> dict:
        """Start ``work`` in a daemon thread and return public status.

        ``progress`` is real, already-known state (for example the
        collection log gathered before the agents start) shown while
        polling — never invented per-agent progress.
        """
        now = time.time()
        job_id = uuid.uuid4().hex
        with self._lock:
            self._cleanup_locked(now)
            self._jobs[job_id] = {
                "job_id": job_id,
                "status": "queued",
                "created_at_epoch": now,
                "updated_at_epoch": now,
                "result": None,
                "error": None,
                "progress": dict(progress or {}),
            }

        def runner() -> None:
            self._update(job_id, status="running")
            try:
                outcome = work()
            except Exception:
                # The app-level work function converts expected
                # DeepCheckUnavailable failures into a safe payload.
                # Anything unexpected still becomes a safe failure,
                # never a raw traceback or provider response.
                outcome = {
                    "ok": False,
                    "status_code": 503,
                    "payload": {
                        "error": ("Deep Check could not finish. "
                                  "The normal result above still stands."),
                        "code": "deep_check_failed",
                        "deep_check": False,
                    },
                }
            if outcome.get("ok"):
                self._update(job_id, status="completed",
                             result=outcome.get("payload") or {})
            else:
                self._update(job_id, status="failed",
                             error=outcome.get("payload") or {})

        thread = threading.Thread(
            target=runner, name=f"signallens-deep-{job_id[:8]}",
            daemon=True)
        thread.start()
        return self.public(job_id) or {
            "job_id": job_id, "status": "queued"}

    def update_progress(self, job_id: str, progress: dict) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job["progress"] = dict(progress or {})
                job["updated_at_epoch"] = time.time()

    def _update(self, job_id: str, *, status: str,
                result: dict | None = None,
                error: dict | None = None) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job["status"] = status
            job["updated_at_epoch"] = time.time()
            if result is not None:
                job["result"] = result
            if error is not None:
                job["error"] = error

    def public(self, job_id: str) -> dict | None:
        """Public job view, or None when unknown/expired."""
        if not isinstance(job_id, str) or len(job_id) != 32:
            return None
        now = time.time()
        with self._lock:
            self._cleanup_locked(now)
            job = self._jobs.get(job_id)
            if job is None:
                return None
            view = {
                "job_id": job_id,
                "status": job["status"],
                "deep_check_job": True,
                "poll_after_ms": 3000,
                "expires_in_seconds": max(
                    0, int(self.ttl_seconds
                           - (now - job["updated_at_epoch"]))),
            }
            progress = job.get("progress") or {}
            if progress:
                view["progress"] = progress
                view["stage"] = progress.get("stage")
                view["stage_label"] = progress.get("stage_label")
                if progress.get("collection_log"):
                    view["collection_log"] = progress["collection_log"]
            if job["status"] == "completed":
                view["result"] = job["result"]
            elif job["status"] == "failed":
                view["error"] = job["error"]
            return view
