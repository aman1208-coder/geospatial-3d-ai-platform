"""Sliding-window latency percentiles (p50/p95/p99), RPS, error counters, and GPU telemetry."""

import math
import shutil
import subprocess
import time
from collections import deque
from typing import Any

import torch


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, math.ceil(q * len(sorted_vals)) - 1))
    return round(sorted_vals[idx], 3)


def sample_gpu_status() -> dict[str, Any]:
    if torch.cuda.is_available():
        dev = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(dev)
        alloc_mb = round(torch.cuda.memory_allocated(dev) / (1024 * 1024), 2)
        reserved_mb = round(torch.cuda.memory_reserved(dev) / (1024 * 1024), 2)
        total_mb = round(props.total_memory / (1024 * 1024), 2)
        util_pct = 0.0
        smi = shutil.which("nvidia-smi")
        if smi:
            try:
                out = subprocess.check_output(
                    [
                        smi,
                        "--query-gpu=utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    timeout=1.5,
                    text=True,
                )
                util_pct = float(out.strip().splitlines()[0])
            except Exception:
                util_pct = 0.0
        return {
            "available": True,
            "device_name": props.name,
            "utilization_percent": util_pct,
            "memory_allocated_mb": alloc_mb,
            "memory_reserved_mb": reserved_mb,
            "memory_total_mb": total_mb,
        }
    return {
        "available": False,
        "device_name": "cpu",
        "utilization_percent": 0.0,
        "memory_allocated_mb": 0.0,
        "memory_reserved_mb": 0.0,
        "memory_total_mb": 0.0,
    }


class InferenceTelemetryCollector:
    TASKS = ("detect", "segment", "depth")

    def __init__(self, max_samples: int = 2000) -> None:
        self._samples: dict[str, deque[tuple[float, float]]] = {
            t: deque(maxlen=max_samples) for t in self.TASKS
        }
        self._requests_total: dict[str, int] = {t: 0 for t in self.TASKS}
        self._errors_total: dict[str, int] = {t: 0 for t in self.TASKS}
        self.inflight: int = 0

    def record_success(self, task: str, latency_ms: float) -> None:
        now = time.monotonic()
        self._requests_total[task] = self._requests_total.get(task, 0) + 1
        if task not in self._samples:
            self._samples[task] = deque(maxlen=2000)
        self._samples[task].append((now, max(0.0, latency_ms)))

    def record_error(self, task: str) -> None:
        self._requests_total[task] = self._requests_total.get(task, 0) + 1
        self._errors_total[task] = self._errors_total.get(task, 0) + 1

    def snapshot(self, *, cache_hits: int, cache_misses: int) -> dict[str, Any]:
        now = time.monotonic()
        window_seconds = 60.0
        per_task: dict[str, dict[str, Any]] = {}

        for task in self.TASKS:
            entries = list(self._samples.get(task, ()))
            latencies = sorted(lat for _, lat in entries)
            recent_count = sum(1 for ts, _ in entries if (now - ts) <= window_seconds)
            mean_ms = round(sum(latencies) / len(latencies), 3) if latencies else 0.0
            per_task[task] = {
                "requests_total": self._requests_total.get(task, 0),
                "errors_total": self._errors_total.get(task, 0),
                "rps_1m": round(recent_count / window_seconds, 4),
                "p50_ms": _percentile(latencies, 0.50),
                "p95_ms": _percentile(latencies, 0.95),
                "p99_ms": _percentile(latencies, 0.99),
                "mean_ms": mean_ms,
            }

        total_cache = cache_hits + cache_misses
        hit_ratio = round(cache_hits / total_cache, 4) if total_cache > 0 else 0.0
        return {
            "inflight_requests": self.inflight,
            "cache": {
                "hits": cache_hits,
                "misses": cache_misses,
                "hit_ratio": hit_ratio,
            },
            "tasks": per_task,
            "gpu": sample_gpu_status(),
        }
