"""
tests/test_metrics.py
=====================
Unit tests for benchmark/metrics.py.

These tests run without a GPU or vLLM server.
They verify the correctness of every formula before running real benchmarks.

Test strategy:
  - Use known inputs with hand-calculated expected outputs.
  - Test edge cases: 0 output tokens, missing first token, failed requests.
  - Test aggregate percentile calculations.
"""

from __future__ import annotations

import pytest

from benchmark.metrics import (
    MetricsAggregator,
    RequestResult,
)

# ---------------------------------------------------------------------------
# RequestResult — derived metric tests
# ---------------------------------------------------------------------------


class TestRequestResultMetrics:
    def _make_result(
        self,
        t_start=0.0,
        t_first_token=None,
        t_end=None,
        n_output_tokens=0,
        success=True,
    ) -> RequestResult:
        r = RequestResult(request_id="test_req")
        r.t_start = t_start
        r.t_first_token = t_first_token
        r.t_end = t_end
        r.n_output_tokens = n_output_tokens
        r.success = success
        return r

    def test_ttft_basic(self):
        """TTFT = t_first_token - t_start"""
        r = self._make_result(t_start=100.0, t_first_token=100.5, t_end=102.0)
        assert r.ttft_sec == pytest.approx(0.5, abs=1e-9)
        assert r.ttft_ms == pytest.approx(500.0, abs=1e-6)

    def test_ttft_none_when_no_first_token(self):
        """TTFT is None when first token was never received."""
        r = self._make_result(t_start=100.0, t_first_token=None)
        assert r.ttft_sec is None
        assert r.ttft_ms is None

    def test_e2e_latency_basic(self):
        """E2E = t_end - t_start"""
        r = self._make_result(t_start=10.0, t_first_token=10.2, t_end=12.5)
        assert r.e2e_latency_sec == pytest.approx(2.5, abs=1e-9)
        assert r.e2e_latency_ms == pytest.approx(2500.0, abs=1e-6)

    def test_e2e_latency_none_when_no_end(self):
        """E2E is None when request did not complete."""
        r = self._make_result(t_start=0.0, t_end=None)
        assert r.e2e_latency_sec is None

    def test_tpot_basic(self):
        """
        TPOT = (t_end - t_first_token) / (n_output_tokens - 1)

        With t_first=1.0, t_end=3.0, n_tokens=5:
            decode_time = 3.0 - 1.0 = 2.0s
            tpot = 2.0 / (5 - 1) = 0.5s = 500ms
        """
        r = self._make_result(
            t_start=0.0,
            t_first_token=1.0,
            t_end=3.0,
            n_output_tokens=5,
        )
        assert r.tpot_sec == pytest.approx(0.5, abs=1e-9)
        assert r.tpot_ms == pytest.approx(500.0, abs=1e-6)

    def test_tpot_none_when_single_token(self):
        """TPOT is undefined when only 1 token generated (denominator = 0)."""
        r = self._make_result(
            t_start=0.0,
            t_first_token=0.1,
            t_end=0.15,
            n_output_tokens=1,
        )
        assert r.tpot_sec is None

    def test_tpot_none_when_zero_tokens(self):
        """TPOT is None when no output tokens."""
        r = self._make_result(t_first_token=0.1, t_end=0.5, n_output_tokens=0)
        assert r.tpot_sec is None

    def test_tpot_none_when_no_first_token(self):
        """TPOT is None when first token time was not recorded."""
        r = self._make_result(t_start=0.0, t_first_token=None, t_end=1.0, n_output_tokens=5)
        assert r.tpot_sec is None

    def test_to_dict_contains_all_fields(self):
        r = self._make_result(
            t_start=0.0, t_first_token=0.1, t_end=0.5, n_output_tokens=3, success=True
        )
        d = r.to_dict()
        required = [
            "request_id",
            "success",
            "ttft_ms",
            "tpot_ms",
            "e2e_latency_ms",
            "n_output_tokens",
            "n_prompt_tokens",
        ]
        for key in required:
            assert key in d, f"Missing key: {key}"

    def test_failed_request_has_no_latency(self):
        r = self._make_result(
            t_start=0.0,
            t_first_token=None,
            t_end=None,
            n_output_tokens=0,
            success=False,
        )
        assert r.ttft_ms is None
        assert r.e2e_latency_ms is None
        assert r.tpot_ms is None


# ---------------------------------------------------------------------------
# MetricsAggregator tests
# ---------------------------------------------------------------------------


def _make_successful_result(
    req_id: str,
    ttft_sec: float,
    tpot_sec: float,
    n_output_tokens: int = 10,
    n_prompt_tokens: int = 128,
) -> RequestResult:
    """Build a synthetic successful RequestResult from desired metric values."""
    r = RequestResult(request_id=req_id)
    r.t_start = 0.0
    r.t_first_token = ttft_sec
    # e2e = ttft + (n_output_tokens - 1) * tpot
    decode_time = (n_output_tokens - 1) * tpot_sec
    r.t_end = ttft_sec + decode_time
    r.n_output_tokens = n_output_tokens
    r.n_prompt_tokens = n_prompt_tokens
    r.success = True
    return r


class TestMetricsAggregator:
    def test_zero_results(self):
        agg = MetricsAggregator()
        summary = agg.aggregate([], wall_time_sec=10.0)
        assert summary.n_successful == 0
        assert summary.n_failed == 0
        assert summary.requests_per_sec == 0.0

    def test_all_failed(self):
        results = []
        for i in range(5):
            r = RequestResult(request_id=f"req_{i}")
            r.t_start = 0.0
            r.success = False
            r.error_message = "Timeout"
            results.append(r)
        agg = MetricsAggregator()
        summary = agg.aggregate(results, wall_time_sec=5.0)
        assert summary.n_failed == 5
        assert summary.n_successful == 0
        assert summary.ttft_mean_ms is None

    def test_throughput_calculation(self):
        """requests_per_sec = n_successful / wall_time"""
        results = [
            _make_successful_result(f"req_{i}", ttft_sec=0.1, tpot_sec=0.05) for i in range(10)
        ]
        agg = MetricsAggregator()
        summary = agg.aggregate(results, wall_time_sec=2.0)
        assert summary.requests_per_sec == pytest.approx(5.0, abs=1e-6)
        assert summary.n_successful == 10

    def test_output_tokens_per_sec(self):
        """output_tokens_per_sec = sum(output_tokens) / wall_time"""
        results = [
            _make_successful_result(f"req_{i}", ttft_sec=0.1, tpot_sec=0.05, n_output_tokens=20)
            for i in range(5)
        ]
        # 5 requests × 20 tokens = 100 tokens over 2.0 seconds = 50 tok/s
        agg = MetricsAggregator()
        summary = agg.aggregate(results, wall_time_sec=2.0)
        assert summary.output_tokens_per_sec == pytest.approx(50.0, abs=1e-6)

    def test_ttft_statistics(self):
        """
        TTFT values: 100ms, 200ms, 300ms, 400ms, 500ms
        Mean = 300ms, p50 = 300ms, p95 ≈ 480ms
        """
        ttft_values_sec = [0.1, 0.2, 0.3, 0.4, 0.5]
        results = [
            _make_successful_result(f"req_{i}", ttft_sec=v, tpot_sec=0.05)
            for i, v in enumerate(ttft_values_sec)
        ]
        agg = MetricsAggregator()
        summary = agg.aggregate(results, wall_time_sec=5.0)

        assert summary.ttft_mean_ms == pytest.approx(300.0, abs=1e-4)
        assert summary.ttft_p50_ms == pytest.approx(300.0, abs=1.0)
        # p95 of [100, 200, 300, 400, 500] via numpy linear interpolation
        import numpy as np

        expected_p95 = float(np.percentile([100, 200, 300, 400, 500], 95))
        assert summary.ttft_p95_ms == pytest.approx(expected_p95, abs=1e-4)

    def test_e2e_latency_computed_correctly(self):
        """
        Single request: TTFT=100ms, TPOT=50ms, 5 tokens
        E2E = TTFT + (n-1) * TPOT = 100 + 4*50 = 300ms
        """
        r = _make_successful_result("req_0", ttft_sec=0.1, tpot_sec=0.05, n_output_tokens=5)
        agg = MetricsAggregator()
        summary = agg.aggregate([r], wall_time_sec=1.0)
        # e2e = t_end - t_start = (0.1 + 4*0.05) - 0.0 = 0.3s = 300ms
        assert summary.e2e_mean_ms == pytest.approx(300.0, abs=1e-4)

    def test_mixed_success_and_failure(self):
        """Failed requests should not contaminate latency stats."""
        results = [
            _make_successful_result("ok_0", ttft_sec=0.1, tpot_sec=0.05),
            _make_successful_result("ok_1", ttft_sec=0.2, tpot_sec=0.05),
        ]
        failed = RequestResult(request_id="fail_0")
        failed.t_start = 0.0
        failed.success = False
        failed.error_message = "Timeout"
        results.append(failed)

        agg = MetricsAggregator()
        summary = agg.aggregate(results, wall_time_sec=3.0)
        assert summary.n_successful == 2
        assert summary.n_failed == 1
        assert summary.ttft_mean_ms == pytest.approx(150.0, abs=1e-4)

    def test_summary_metadata_passthrough(self):
        """Metadata kwargs are correctly stored on the summary."""
        kwargs = {
            "model": "facebook/opt-125m",
            "dtype": "float16",
            "concurrency": 4,
            "experiment_tag": "test",
        }
        r = _make_successful_result("req_0", ttft_sec=0.1, tpot_sec=0.05)
        agg = MetricsAggregator()
        summary = agg.aggregate([r], wall_time_sec=1.0, summary_kwargs=kwargs)
        assert summary.model == "facebook/opt-125m"
        assert summary.concurrency == 4

    def test_timeouts_are_counted_and_excluded_from_latency(self):
        ok = _make_successful_result("ok", ttft_sec=0.1, tpot_sec=0.05)
        timed = RequestResult(request_id="timed_out")
        timed.t_start = 0.0
        timed.t_end = 1.0
        timed.success = False
        timed.timed_out = True
        timed.error_message = "Timeout after 1s"

        summary = MetricsAggregator().aggregate([ok, timed], wall_time_sec=2.0)
        assert summary.n_successful == 1
        assert summary.n_failed == 1
        assert summary.n_timeout == 1
        assert summary.ttft_mean_ms == pytest.approx(100.0, abs=1e-4)

    def test_summary_to_dict_serializable(self):
        """BenchmarkSummary.to_dict() must produce a JSON-serializable dict."""
        import json

        r = _make_successful_result("req_0", ttft_sec=0.1, tpot_sec=0.05)
        agg = MetricsAggregator()
        summary = agg.aggregate([r], wall_time_sec=1.0)
        d = summary.to_dict()
        # Should not raise
        json.dumps(d, default=str)
