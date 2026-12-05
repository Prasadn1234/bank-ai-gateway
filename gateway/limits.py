"""Admission control: rate limits and budget reservation.

Check-and-update runs with no await in between, so it is atomic on one event loop.
Across gateway replicas this would be a Redis Lua script or a token-bucket service.
"""
from __future__ import annotations

import time
from collections import defaultdict, deque


class RateLimiter:
    def __init__(self) -> None:
        self.hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str, rpm: int) -> bool:
        now, q = time.monotonic(), self.hits[key]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= rpm:
            return False
        q.append(now)
        return True


class Budget:
    def __init__(self) -> None:
        self.spent: dict[str, float] = defaultdict(float)
        self.reserved: dict[str, float] = defaultdict(float)

    def reserve(self, key: str, amount: float, limit: float) -> bool:
        if self.spent[key] + self.reserved[key] + amount > limit:
            return False
        self.reserved[key] += amount
        return True

    def settle(self, key: str, reserved: float, actual: float) -> None:
        self.reserved[key] -= reserved
        self.spent[key] += actual
