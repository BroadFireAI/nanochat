"""
Lightweight request metrics with sliding window. No external dependencies.
"""

import threading
import time
from collections import deque
from dataclasses import dataclass


@dataclass
class RequestRecord:
    timestamp: float
    latency_ms: float
    ttft_ms: float
    tokens_generated: int
    input_tokens: int
    error: bool


class MetricsCollector:

    def __init__(self, window_seconds: float = 300.0):
        self.start_time = time.monotonic()
        self.window_seconds = window_seconds
        self._records: deque[RequestRecord] = deque()
        self.total_requests = 0
        self.total_tokens = 0
        self.total_input_tokens = 0
        self.total_errors = 0
        self._active_requests = 0
        self._queued_requests = 0
        self._lock = threading.Lock()

    # --- Queue / active request tracking ---

    def enter_queue(self):
        with self._lock:
            self._queued_requests += 1

    def leave_queue(self):
        with self._lock:
            self._queued_requests = max(0, self._queued_requests - 1)

    def start_request(self):
        with self._lock:
            self._active_requests += 1

    def end_request(self):
        with self._lock:
            self._active_requests = max(0, self._active_requests - 1)

    # --- Recording ---

    def record(self, latency_ms: float, tokens_generated: int,
               ttft_ms: float = 0.0, input_tokens: int = 0):
        now = time.monotonic()
        self._records.append(RequestRecord(
            now, latency_ms, ttft_ms, tokens_generated, input_tokens, error=False,
        ))
        self.total_requests += 1
        self.total_tokens += tokens_generated
        self.total_input_tokens += input_tokens
        self._prune(now)

    def record_error(self):
        now = time.monotonic()
        self._records.append(RequestRecord(
            now, latency_ms=0.0, ttft_ms=0.0, tokens_generated=0,
            input_tokens=0, error=True,
        ))
        self.total_requests += 1
        self.total_errors += 1
        self._prune(now)

    def _prune(self, now: float):
        cutoff = now - self.window_seconds
        while self._records and self._records[0].timestamp < cutoff:
            self._records.popleft()

    # --- Snapshots ---

    @staticmethod
    def _percentile(sorted_vals: list[float], pct: float) -> float:
        if not sorted_vals:
            return 0.0
        idx = int(len(sorted_vals) * pct)
        return sorted_vals[min(idx, len(sorted_vals) - 1)]

    def _window_snapshot(self, records: list[RequestRecord]) -> dict:
        """Compute stats for a window of records."""
        ok = [r for r in records if not r.error]
        if not ok:
            return {
                "requests": len(records),
                "tokens_generated": 0,
                "input_tokens": 0,
                "requests_per_second": 0.0,
                "tokens_per_second": 0.0,
                "latency_p50_ms": 0.0,
                "latency_p99_ms": 0.0,
                "ttft_avg_ms": 0.0,
                "ttft_p50_ms": 0.0,
                "ttft_p99_ms": 0.0,
                "avg_input_tokens": 0.0,
                "avg_output_tokens": 0.0,
            }

        latencies = sorted(r.latency_ms for r in ok)
        ttfts = sorted(r.ttft_ms for r in ok if r.ttft_ms > 0)
        window_tokens = sum(r.tokens_generated for r in ok)
        window_input = sum(r.input_tokens for r in ok)
        window_duration = records[-1].timestamp - records[0].timestamp if len(records) > 1 else 1.0
        window_duration = max(window_duration, 1e-6)

        return {
            "requests": len(records),
            "tokens_generated": window_tokens,
            "input_tokens": window_input,
            "requests_per_second": round(len(ok) / window_duration, 2),
            "tokens_per_second": round(window_tokens / window_duration, 2),
            "latency_p50_ms": round(self._percentile(latencies, 0.50), 1),
            "latency_p99_ms": round(self._percentile(latencies, 0.99), 1),
            "ttft_avg_ms": round(sum(ttfts) / len(ttfts), 1) if ttfts else 0.0,
            "ttft_p50_ms": round(self._percentile(ttfts, 0.50), 1),
            "ttft_p99_ms": round(self._percentile(ttfts, 0.99), 1),
            "avg_input_tokens": round(window_input / len(ok), 1),
            "avg_output_tokens": round(window_tokens / len(ok), 1),
        }

    def snapshot(self) -> dict:
        now = time.monotonic()
        self._prune(now)
        uptime = now - self.start_time
        records = list(self._records)

        # Full-window stats (used for top-level fields)
        full = self._window_snapshot(records)

        # Windowed snapshots
        windows = {}
        for label, secs in [("5s", 5.0), ("1m", 60.0), ("5m", 300.0)]:
            cutoff = now - secs
            w_records = [r for r in records if r.timestamp >= cutoff]
            windows[label] = self._window_snapshot(w_records)

        with self._lock:
            active = self._active_requests
            queued = self._queued_requests

        return {
            "uptime_seconds": round(uptime, 1),
            "total_requests": self.total_requests,
            "total_tokens_generated": self.total_tokens,
            "total_input_tokens": self.total_input_tokens,
            "total_errors": self.total_errors,
            "active_requests": active,
            "queued_requests": queued,
            "requests_per_second": full["requests_per_second"],
            "tokens_per_second": full["tokens_per_second"],
            "latency_p50_ms": full["latency_p50_ms"],
            "latency_p99_ms": full["latency_p99_ms"],
            "ttft_avg_ms": full["ttft_avg_ms"],
            "ttft_p50_ms": full["ttft_p50_ms"],
            "ttft_p99_ms": full["ttft_p99_ms"],
            "avg_input_tokens": full["avg_input_tokens"],
            "avg_output_tokens": full["avg_output_tokens"],
            "windows": windows,
        }
