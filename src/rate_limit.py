"""Small per-IP sliding-window rate limiter (Phase 2).

Deliberately dependency-free and per-process: SignalLens runs as one
Flask app (locally, or two Gunicorn workers on Render), so this is an
abuse brake, not a distributed quota system.  With two workers the
effective limit is at most twice the configured value; that is stated
in PHASE2_GUIDE.md rather than hidden.

Limits are generous enough for normal human use.
They exist so one client cannot hammer the ML model, the link
fetcher, or the live evidence search in a loop.
"""

from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass


@dataclass(frozen=True)
class RateDecision:
    allowed: bool
    limit: int
    remaining: int
    retry_after_seconds: int
    reset_seconds: int


def env_int(name: str, default: int, *, minimum: int = 1,
            maximum: int = 100_000) -> int:
    """Read a bounded integer limit from the environment."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


class SlidingWindowLimiter:
    """Thread-safe sliding-window limiter with bounded memory."""

    def __init__(self, *, max_keys: int = 10_000, clock=time.monotonic):
        self._hits: OrderedDict[str, deque] = OrderedDict()
        self._lock = threading.Lock()
        self._max_keys = max_keys
        self._clock = clock

    def check(self, key: str, limit: int, window_seconds: int) -> RateDecision:
        now = self._clock()
        cutoff = now - window_seconds
        with self._lock:
            hits = self._hits.get(key)
            if hits is None:
                # Bound memory: an attacker rotating IPs must not grow
                # this dict without limit.  Oldest keys go first.
                while len(self._hits) >= self._max_keys:
                    self._hits.popitem(last=False)
                hits = deque()
                self._hits[key] = hits
            else:
                self._hits.move_to_end(key)
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= limit:
                retry = max(1, int(hits[0] + window_seconds - now) + 1)
                return RateDecision(
                    allowed=False, limit=limit, remaining=0,
                    retry_after_seconds=retry, reset_seconds=retry)
            hits.append(now)
            reset = max(1, int(hits[0] + window_seconds - now) + 1)
            return RateDecision(
                allowed=True, limit=limit,
                remaining=max(0, limit - len(hits)),
                retry_after_seconds=0, reset_seconds=reset)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()
