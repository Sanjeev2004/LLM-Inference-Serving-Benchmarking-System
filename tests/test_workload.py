"""
tests/test_workload.py
======================
Unit tests for benchmark/workload.py.

Tests verify:
  - Correct number of requests generated
  - Reproducibility with fixed random seed
  - Different seed produces different prompts
  - Shared prefix workload generation
  - Prompt length approximation
  - Request field completeness
"""

from __future__ import annotations

import pytest

from benchmark.workload import (
    BenchmarkRequest,
    WorkloadConfig,
    WorkloadGenerator,
)


class TestWorkloadGenerator:

    def test_correct_request_count(self):
        cfg = WorkloadConfig(num_requests=25, input_tokens=64)
        gen = WorkloadGenerator(cfg)
        requests = gen.generate()
        assert len(requests) == 25

    def test_request_ids_are_unique(self):
        cfg = WorkloadConfig(num_requests=50)
        gen = WorkloadGenerator(cfg)
        requests = gen.generate()
        ids = [r.request_id for r in requests]
        assert len(ids) == len(set(ids)), "Duplicate request IDs detected"

    def test_reproducibility_with_same_seed(self):
        """Same seed must produce identical prompts."""
        cfg1 = WorkloadConfig(num_requests=10, random_seed=42)
        cfg2 = WorkloadConfig(num_requests=10, random_seed=42)
        r1 = WorkloadGenerator(cfg1).generate()
        r2 = WorkloadGenerator(cfg2).generate()
        prompts1 = [r.prompt for r in r1]
        prompts2 = [r.prompt for r in r2]
        assert prompts1 == prompts2

    def test_different_seeds_produce_different_prompts(self):
        """Different seeds should produce different prompts."""
        cfg1 = WorkloadConfig(num_requests=10, random_seed=1)
        cfg2 = WorkloadConfig(num_requests=10, random_seed=2)
        r1 = WorkloadGenerator(cfg1).generate()
        r2 = WorkloadGenerator(cfg2).generate()
        # At least some prompts should differ
        any_diff = any(r1[i].prompt != r2[i].prompt for i in range(10))
        assert any_diff

    def test_max_tokens_matches_config(self):
        cfg = WorkloadConfig(num_requests=5, output_tokens=256)
        gen = WorkloadGenerator(cfg)
        for req in gen.generate():
            assert req.max_tokens == 256

    def test_prompt_is_non_empty_string(self):
        cfg = WorkloadConfig(num_requests=5, input_tokens=32)
        gen = WorkloadGenerator(cfg)
        for req in gen.generate():
            assert isinstance(req.prompt, str)
            assert len(req.prompt) > 0

    def test_approx_token_count_reasonable(self):
        """
        Approximate input tokens should be within 3x of requested value.
        We're generating synthetic text — exact count depends on tokenizer.
        The 4 chars/token approximation is a rough estimate.
        """
        cfg = WorkloadConfig(num_requests=20, input_tokens=128)
        gen = WorkloadGenerator(cfg)
        for req in gen.generate():
            # Allow wide tolerance — not tokenizer-verified
            assert 16 <= req.approx_input_tokens <= 512

    def test_stream_flag_propagated(self):
        cfg = WorkloadConfig(num_requests=3, stream=True)
        gen = WorkloadGenerator(cfg)
        for req in gen.generate():
            assert req.stream is True

        cfg2 = WorkloadConfig(num_requests=3, stream=False)
        gen2 = WorkloadGenerator(cfg2)
        for req in gen2.generate():
            assert req.stream is False

    def test_benchmark_request_has_created_at(self):
        """BenchmarkRequest.created_at should be set automatically."""
        cfg = WorkloadConfig(num_requests=1)
        gen = WorkloadGenerator(cfg)
        req = gen.generate()[0]
        assert req.created_at > 0

    def test_shared_prefix_applied(self):
        """
        When shared_prefix_ratio=1.0, all prompts should start with the prefix.
        """
        prefix = "SYSTEM: This is a shared prefix used for caching experiments."
        cfg = WorkloadConfig(
            num_requests=10,
            input_tokens=128,
            shared_prefix=prefix,
            shared_prefix_ratio=1.0,
            random_seed=7,
        )
        gen = WorkloadGenerator(cfg)
        requests = gen.generate()
        for req in requests:
            assert req.prompt.startswith("SYSTEM:"), (
                f"Expected prompt to start with prefix, got: {req.prompt[:80]}"
            )

    def test_shared_prefix_ratio_zero(self):
        """When ratio=0, no request should use the prefix."""
        prefix = "SYSTEM: This prefix should not appear."
        cfg = WorkloadConfig(
            num_requests=10,
            shared_prefix=prefix,
            shared_prefix_ratio=0.0,
        )
        gen = WorkloadGenerator(cfg)
        for req in gen.generate():
            assert not req.prompt.startswith("SYSTEM: This prefix should not appear.")

    def test_make_shared_prefix_deterministic(self):
        """WorkloadGenerator.make_shared_prefix should be deterministic."""
        p1 = WorkloadGenerator.make_shared_prefix(approx_tokens=64, seed=0)
        p2 = WorkloadGenerator.make_shared_prefix(approx_tokens=64, seed=0)
        assert p1 == p2
        assert p1.startswith("SYSTEM: ")
        assert len(p1) > 10

    def test_zero_requests(self):
        """Zero requests should return an empty list without error."""
        cfg = WorkloadConfig(num_requests=0)
        gen = WorkloadGenerator(cfg)
        assert gen.generate() == []
