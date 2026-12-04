"""Formula tests for the analytical memory helpers."""

from __future__ import annotations

from profiling.memory_profiler import (
    estimate_kv_cache_bytes_per_token,
    estimate_model_weight_bytes,
    is_likely_oom_error,
)


def test_weight_bytes_follow_dtype_width():
    assert estimate_model_weight_bytes(125_000_000, "float16") == 250_000_000
    assert estimate_model_weight_bytes(125_000_000, "float32") == 500_000_000


def test_kv_cache_bytes_per_token():
    # 2 (K and V) * layers * heads * head_dim * bytes
    assert estimate_kv_cache_bytes_per_token(12, 12, 64, "float16") == 2 * 12 * 12 * 64 * 2


def test_oom_heuristic():
    assert is_likely_oom_error("CUDA out of memory. Tried to allocate 2.00 GiB")
    assert not is_likely_oom_error("connection refused")
    assert not is_likely_oom_error(None)
    assert not is_likely_oom_error("")
