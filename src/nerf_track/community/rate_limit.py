"""In-memory sliding-window rate limiter using ephemeral hourly-rotated salted hashes."""

from __future__ import annotations

import hashlib
import secrets
import threading
import time
from collections import deque


class SlidingWindowRateLimiter:
    """Zero-IP-persistence rate limiter keyed on ephemeral salted SHA-256."""

    def __init__(self, *, max_requests: int = 20, window_seconds: int = 3600) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._salt = secrets.token_hex(16)
        self._salt_epoch = int(time.time() // 3600)
        self._buckets: dict[str, deque[float]] = {}

    def _hash_key(self, raw_key: str, now: float) -> str:
        epoch = int(now // 3600)
        if epoch != self._salt_epoch:
            self._salt = secrets.token_hex(16)
            self._salt_epoch = epoch
            self._buckets.clear()
        return hashlib.sha256(f"{self._salt}:{raw_key}".encode("utf-8")).hexdigest()

    def allow(self, raw_key: str, now: float | None = None) -> bool:
        ts = time.time() if now is None else now
        with self._lock:
            hashed = self._hash_key(raw_key or "anon", ts)
            dq = self._buckets.setdefault(hashed, deque())
            cutoff = ts - self.window_seconds
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                return False
            dq.append(ts)
            return True
