"""CPU latency, peak RSS memory, and model disk-size benchmarking."""

from __future__ import annotations

import os
from pathlib import Path
import platform
import time
from typing import Callable

import numpy as np
import psutil


def measure_rss_mb() -> float:
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024.0 * 1024.0)


def benchmark_callable(
    fn: Callable[[], object],
    warmup: int = 3,
    iterations: int = 20,
) -> dict[str, float]:
    """Measure p50/p95 latency (ms) and peak RSS delta (MB) on current hardware."""
    for _ in range(warmup):
        fn()

    rss_before = measure_rss_mb()
    peak_rss = rss_before
    latencies_ms: list[float] = []

    for _ in range(iterations):
        t0 = time.perf_counter()
        fn()
        dt = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt)
        peak_rss = max(peak_rss, measure_rss_mb())

    arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(np.mean(arr)),
        "rss_before_mb": float(rss_before),
        "peak_rss_mb": float(peak_rss),
        "platform": platform.machine(),
    }


def directory_size_mb(path: str | Path) -> float:
    p = Path(path)
    if p.is_file():
        return p.stat().st_size / (1024.0 * 1024.0)
    total = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    return total / (1024.0 * 1024.0)
