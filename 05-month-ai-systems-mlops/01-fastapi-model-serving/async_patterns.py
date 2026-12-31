"""Small, dependency-free examples of safe async patterns for model-serving."""
from __future__ import annotations
import asyncio
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

T = TypeVar("T")

class BoundedInferencePool:
    """Bound CPU-bound work; use from async handlers or worker services."""
    def __init__(self, max_workers: int = 4, max_in_flight: int = 16):
        if max_workers < 1 or max_in_flight < 1:
            raise ValueError("worker and in-flight limits must be positive")
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._semaphore = asyncio.Semaphore(max_in_flight)

    async def run(self, fn: Callable[..., T], *args, **kwargs) -> T:
        loop = asyncio.get_running_loop()
        async with self._semaphore:
            return await loop.run_in_executor(self._executor, lambda: fn(*args, **kwargs))

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)


def validate_batch_size(items: Sequence[object], maximum: int = 128) -> None:
    if maximum < 1:
        raise ValueError("maximum must be positive")
    if not items:
        raise ValueError("batch must not be empty")
    if len(items) > maximum:
        raise ValueError(f"batch has {len(items)} items; maximum is {maximum}")

if __name__ == "__main__":
    validate_batch_size([1, 2, 3])
    print("Batch validation OK")
