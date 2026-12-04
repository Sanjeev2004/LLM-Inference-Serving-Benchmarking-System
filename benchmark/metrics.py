"""
benchmark/metrics.py
====================
Metric calculation for LLM inference benchmarking.

Every formula is documented explicitly. No numbers are hardcoded —
all calculations operate on raw per-request timing data collected
by client.py.

Formulas
--------
TTFT (Time to First Token):
    TTFT = t_first_token - t_request_start

    Measures prefill latency. Dominated by input sequence length and
    server load (queuing time). Units: seconds (stored), reported in ms.

TPOT (Time Per Output Token):
    TPOT = (t_completion - t_first_token) / (n_output_tokens - 1)

    Only valid when n_output_tokens >= 2. Measures the decode step cost
    per generated token. Units: seconds (stored), reported in ms.

E2E Latency (End-to-End):
    E2E = t_completion - t_request_start

    Total wall-clock time from request send to final token received.

Throughput:
    requests_per_second = n_successful / total_wall_time
    output_tokens_per_second = sum(output_tokens) / total_wall_time

Percentiles (p50, p95, p99):
    Computed over the per-request distribution of each metric.
    p99 is important for tail latency — what the worst 1% of users see.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Per-request result
# ---------------------------------------------------------------------------


@dataclass
class RequestResult:
    """
    Timing and token data collected for a single request.

    Timestamps use time.monotonic() for measurement accuracy.
    Do NOT use time.time() for latency math — it can drift.
    """

    request_id: str

    # Raw timestamps (monotonic seconds)
    t_start: float = 0.0  # time.monotonic() when request was sent
    t_first_token: float | None = None  # time.monotonic() of first token chunk
    t_end: float | None = None  # time.monotonic() when stream finished

    # Token counts
    n_prompt_tokens: int = 0  # reported by server in usage field (if available)
    n_output_tokens: int = 0  # counted from streamed chunks

    # Status
    success: bool = False
    timed_out: bool = False
    error_message: str | None = None
    http_status: int | None = None

    # ---------------------------------------------------------------------------
    # Derived metrics (computed properties)
    # ---------------------------------------------------------------------------

    @property
    def ttft_sec(self) -> float | None:
        """Time to First Token in seconds. None if first token never received."""
        if self.t_first_token is None:
            return None
        return self.t_first_token - self.t_start

    @property
    def e2e_latency_sec(self) -> float | None:
        """End-to-end latency in seconds. None if request did not complete."""
        if self.t_end is None:
            return None
        return self.t_end - self.t_start

    @property
    def tpot_sec(self) -> float | None:
        """
        Time Per Output Token in seconds.

        Only valid when:
          - t_first_token and t_end are both recorded
          - n_output_tokens >= 2 (need at least 2 tokens for inter-token interval)
        """
        if self.t_first_token is None or self.t_end is None:
            return None
        if self.n_output_tokens < 2:
            return None
        decode_time = self.t_end - self.t_first_token
        return decode_time / (self.n_output_tokens - 1)

    @property
    def ttft_ms(self) -> float | None:
        v = self.ttft_sec
        return v * 1000 if v is not None else None

    @property
    def e2e_latency_ms(self) -> float | None:
        v = self.e2e_latency_sec
        return v * 1000 if v is not None else None

    @property
    def tpot_ms(self) -> float | None:
        v = self.tpot_sec
        return v * 1000 if v is not None else None

    def to_dict(self) -> dict:
        """Serialize to a flat dict suitable for CSV/JSON storage."""
        return {
            "request_id": self.request_id,
            "success": self.success,
            "timed_out": self.timed_out,
            "http_status": self.http_status,
            "error_message": self.error_message,
            "n_prompt_tokens": self.n_prompt_tokens,
            "n_output_tokens": self.n_output_tokens,
            "ttft_ms": self.ttft_ms,
            "tpot_ms": self.tpot_ms,
            "e2e_latency_ms": self.e2e_latency_ms,
            # Raw timestamps (for debugging)
            "t_start": self.t_start,
            "t_first_token": self.t_first_token,
            "t_end": self.t_end,
        }


# ---------------------------------------------------------------------------
# Aggregate results
# ---------------------------------------------------------------------------


@dataclass
class BenchmarkSummary:
    """
    Aggregated metrics across all requests in a benchmark run.

    Populated by MetricsAggregator.aggregate().
    All latency values are in milliseconds.
    All throughput values are per second.
    """

    # Run metadata
    experiment_tag: str = ""
    model: str = ""
    dtype: str = ""
    quantization: str | None = None
    concurrency: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    num_requests: int = 0
    timestamp: str = ""

    # Request counts
    n_successful: int = 0
    n_failed: int = 0
    n_timeout: int = 0

    # Throughput
    total_wall_time_sec: float = 0.0
    requests_per_sec: float = 0.0
    output_tokens_per_sec: float = 0.0
    total_tokens_per_sec: float = 0.0

    # TTFT statistics (ms)
    ttft_mean_ms: float | None = None
    ttft_median_ms: float | None = None
    ttft_p50_ms: float | None = None
    ttft_p95_ms: float | None = None
    ttft_p99_ms: float | None = None
    ttft_min_ms: float | None = None
    ttft_max_ms: float | None = None
    ttft_std_ms: float | None = None

    # TPOT statistics (ms)
    tpot_mean_ms: float | None = None
    tpot_p50_ms: float | None = None
    tpot_p95_ms: float | None = None
    tpot_p99_ms: float | None = None

    # E2E latency statistics (ms)
    e2e_mean_ms: float | None = None
    e2e_median_ms: float | None = None
    e2e_p50_ms: float | None = None
    e2e_p95_ms: float | None = None
    e2e_p99_ms: float | None = None
    e2e_min_ms: float | None = None
    e2e_max_ms: float | None = None
    e2e_std_ms: float | None = None

    # GPU metrics (filled by GPU monitor after merge)
    gpu_util_mean_pct: float | None = None
    gpu_util_max_pct: float | None = None
    vram_mean_gb: float | None = None
    vram_peak_gb: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Aggregator
# ---------------------------------------------------------------------------


class MetricsAggregator:
    """
    Computes aggregate statistics from a list of RequestResult objects.

    Usage:
        agg = MetricsAggregator()
        summary = agg.aggregate(results, wall_time_sec=elapsed)
    """

    @staticmethod
    def _percentiles(values: list[float], qs: list[float]) -> list[float]:
        """
        Compute percentiles using numpy linear interpolation.

        Args:
            values: Non-empty list of numeric values.
            qs:     Percentile values in [0, 100].

        Returns:
            List of percentile values matching the order of qs.
        """
        arr = np.array(values, dtype=np.float64)
        return [float(np.percentile(arr, q)) for q in qs]

    @staticmethod
    def _stats(values: list[float]) -> dict:
        """Return mean, median, std, min, max, p50, p95, p99 for a list."""
        if not values:
            return {k: None for k in ["mean", "median", "std", "min", "max", "p50", "p95", "p99"]}
        arr = np.array(values, dtype=np.float64)
        p50, p95, p99 = MetricsAggregator._percentiles(values, [50, 95, 99])
        return {
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "std": float(np.std(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "p50": p50,
            "p95": p95,
            "p99": p99,
        }

    def aggregate(
        self,
        results: list[RequestResult],
        wall_time_sec: float,
        summary_kwargs: dict | None = None,
    ) -> BenchmarkSummary:
        """
        Aggregate per-request results into a BenchmarkSummary.

        Args:
            results:        List of RequestResult from the benchmark run.
            wall_time_sec:  Total elapsed wall-clock time for the run.
            summary_kwargs: Optional dict of metadata fields (model, dtype, etc.)
                            to populate on the summary.

        Returns:
            Populated BenchmarkSummary.
        """
        summary = BenchmarkSummary(**(summary_kwargs or {}))
        summary.num_requests = len(results)
        summary.total_wall_time_sec = wall_time_sec

        successful = [r for r in results if r.success]
        failed = [r for r in results if not r.success]

        summary.n_successful = len(successful)
        summary.n_failed = len(failed)
        # Timeouts are a subset of failures. They are counted even when every
        # request failed, so a dead server is visible as timeouts rather than
        # only as an empty latency distribution.
        summary.n_timeout = sum(1 for r in results if r.timed_out)

        if not successful:
            return summary

        # --- Throughput ---
        total_output_tokens = sum(r.n_output_tokens for r in successful)
        total_input_tokens = sum(r.n_prompt_tokens for r in successful)

        if wall_time_sec > 0:
            summary.requests_per_sec = summary.n_successful / wall_time_sec
            summary.output_tokens_per_sec = total_output_tokens / wall_time_sec
            summary.total_tokens_per_sec = (
                total_output_tokens + total_input_tokens
            ) / wall_time_sec

        # --- TTFT ---
        ttft_values = [r.ttft_ms for r in successful if r.ttft_ms is not None]
        if ttft_values:
            s = self._stats(ttft_values)
            summary.ttft_mean_ms = s["mean"]
            summary.ttft_median_ms = s["median"]
            summary.ttft_p50_ms = s["p50"]
            summary.ttft_p95_ms = s["p95"]
            summary.ttft_p99_ms = s["p99"]
            summary.ttft_min_ms = s["min"]
            summary.ttft_max_ms = s["max"]
            summary.ttft_std_ms = s["std"]

        # --- TPOT ---
        tpot_values = [r.tpot_ms for r in successful if r.tpot_ms is not None]
        if tpot_values:
            s = self._stats(tpot_values)
            summary.tpot_mean_ms = s["mean"]
            summary.tpot_p50_ms = s["p50"]
            summary.tpot_p95_ms = s["p95"]
            summary.tpot_p99_ms = s["p99"]

        # --- E2E latency ---
        e2e_values = [r.e2e_latency_ms for r in successful if r.e2e_latency_ms is not None]
        if e2e_values:
            s = self._stats(e2e_values)
            summary.e2e_mean_ms = s["mean"]
            summary.e2e_median_ms = s["median"]
            summary.e2e_p50_ms = s["p50"]
            summary.e2e_p95_ms = s["p95"]
            summary.e2e_p99_ms = s["p99"]
            summary.e2e_min_ms = s["min"]
            summary.e2e_max_ms = s["max"]
            summary.e2e_std_ms = s["std"]

        return summary


def format_metric(value: float | None, decimals: int = 1, suffix: str = "") -> str:
    """Format a metric that may be missing when every request failed."""
    if value is None:
        return "n/a"
    return f"{value:.{decimals}f}{suffix}"
