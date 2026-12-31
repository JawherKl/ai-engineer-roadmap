from __future__ import annotations
import hashlib, threading, time
from collections import OrderedDict
from typing import Any

class TTLCache:
    """Small bounded, thread-safe TTL cache. Keys must already include auth scope."""
    def __init__(self, max_items: int = 512, ttl_seconds: float = 60.0):
        if max_items < 1 or ttl_seconds < 0:
            raise ValueError("max_items must be positive and ttl_seconds non-negative")
        self.max_items, self.ttl_seconds = max_items, ttl_seconds
        self._data: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.RLock()
        self.hits = self.misses = 0

    @staticmethod
    def key(tenant_id: str, query: str, scope: str = "public") -> str:
        raw = f"{tenant_id}|{scope}|{' '.join(query.lower().split())}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, key: str):
        with self._lock:
            item = self._data.get(key)
            if item is None:
                self.misses += 1
                return None
            expires, value = item
            if expires < time.monotonic():
                self._data.pop(key, None)
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return value

    def set(self, key: str, value: Any):
        if self.ttl_seconds == 0:
            return
        with self._lock:
            self._data[key] = (time.monotonic() + self.ttl_seconds, value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_items:
                self._data.popitem(last=False)

    def stats(self) -> dict:
        with self._lock:
            return {"items": len(self._data), "hits": self.hits, "misses": self.misses}
