"""
benchmark/workload.py
=====================
Prompt generation and request scheduling.

Responsibilities:
  - Generate synthetic prompts of a specified approximate token length.
  - Support a "shared prefix" workload for KV/prefix caching experiments.
  - Produce deterministic output via a fixed random seed.
  - Return BenchmarkRequest objects consumed by client.py.

Design notes:
  - We generate prompts from a fixed vocabulary to control token count
    without requiring a running tokenizer (the tokenizer tokenizes
    differently per model, so we use a rough word-to-token ratio of ~0.75).
  - For exact token counts in experiments, pass a tokenizer at construction.
  - Token count approximation: 1 token ≈ 4 characters (English, BPE).
"""

from __future__ import annotations

import random
import string
import time
from dataclasses import dataclass, field

# Approximate characters per token for English BPE tokenizers.
# Actual ratio varies by model (GPT-2 style: ~4 chars/token).
_CHARS_PER_TOKEN: float = 4.0

# Word bank used for synthetic prompt generation.
# Large enough to avoid obvious repetition in long prompts.
_WORD_BANK: list[str] = [
    "the",
    "quick",
    "brown",
    "fox",
    "jumps",
    "over",
    "lazy",
    "dog",
    "artificial",
    "intelligence",
    "machine",
    "learning",
    "neural",
    "network",
    "transformer",
    "attention",
    "mechanism",
    "language",
    "model",
    "inference",
    "benchmark",
    "latency",
    "throughput",
    "token",
    "sequence",
    "embedding",
    "gradient",
    "optimizer",
    "training",
    "evaluation",
    "dataset",
    "batch",
    "memory",
    "cache",
    "kernel",
    "compute",
    "parallel",
    "distributed",
    "quantization",
    "precision",
    "floating",
    "point",
    "integer",
    "byte",
    "server",
    "client",
    "request",
    "response",
    "streaming",
    "asynchronous",
    "concurrent",
    "queue",
    "scheduler",
    "allocator",
    "buffer",
    "tensor",
    "matrix",
    "vector",
    "multiplication",
    "softmax",
    "normalization",
    "layer",
    "encoder",
    "decoder",
    "generation",
    "sampling",
    "temperature",
    "top",
    "probability",
    "distribution",
    "logit",
    "vocabulary",
    "tokenizer",
    "context",
    "window",
    "position",
    "encoding",
    "head",
    "dimension",
    "hidden",
    "state",
    "weight",
    "bias",
    "activation",
    "function",
    "relu",
    "system",
    "performance",
    "optimization",
    "profiling",
    "monitoring",
    "gpu",
    "cuda",
    "nvidia",
    "hardware",
    "accelerator",
    "pipeline",
]


@dataclass
class BenchmarkRequest:
    """
    A single request to be sent to the vLLM server.

    Attributes:
        request_id:     Unique identifier for tracking.
        prompt:         The text prompt to send.
        max_tokens:     Maximum number of output tokens to request.
        approx_input_tokens: Estimated number of input tokens (pre-send).
        created_at:     Wall-clock Unix timestamp when this request object was created.
        stream:         Whether to request a streaming response.
    """

    request_id: str
    prompt: str
    max_tokens: int
    approx_input_tokens: int
    created_at: float = field(default_factory=time.time)
    stream: bool = True


@dataclass
class WorkloadConfig:
    """Parameters for workload generation."""

    num_requests: int = 50
    input_tokens: int = 128  # approximate tokens per prompt
    output_tokens: int = 128  # max_tokens per completion
    random_seed: int = 42
    stream: bool = True
    shared_prefix: str | None = None  # for caching experiments
    shared_prefix_ratio: float = 0.5  # fraction of requests sharing the prefix


class WorkloadGenerator:
    """
    Generates lists of BenchmarkRequest objects.

    Usage:
        gen = WorkloadGenerator(WorkloadConfig(num_requests=100, input_tokens=256))
        requests = gen.generate()
    """

    def __init__(self, config: WorkloadConfig) -> None:
        self.config = config
        self._rng = random.Random(config.random_seed)

    def _generate_prompt(self, approx_tokens: int) -> str:
        """
        Generate a synthetic English-like prompt of approximately `approx_tokens` tokens.

        The approximation uses 4 chars/token. Actual token count varies by tokenizer.
        """
        target_chars = int(approx_tokens * _CHARS_PER_TOKEN)
        words: list[str] = []
        char_count = 0

        while char_count < target_chars:
            word = self._rng.choice(_WORD_BANK)
            words.append(word)
            char_count += len(word) + 1  # +1 for space

        prompt = " ".join(words)
        # Capitalize first letter for naturalness
        return prompt[0].upper() + prompt[1:] if prompt else prompt

    def _make_request_id(self, index: int) -> str:
        suffix = "".join(self._rng.choices(string.ascii_lowercase, k=6))
        return f"req_{index:05d}_{suffix}"

    def generate(self) -> list[BenchmarkRequest]:
        """
        Generate `num_requests` BenchmarkRequest objects.

        If `shared_prefix` is set, a fraction of requests will start with
        that prefix (used for KV/prefix caching experiments).
        """
        requests: list[BenchmarkRequest] = []
        cfg = self.config

        for i in range(cfg.num_requests):
            use_prefix = (
                cfg.shared_prefix is not None and self._rng.random() < cfg.shared_prefix_ratio
            )

            if use_prefix and cfg.shared_prefix:
                # Build prompt: shared prefix + unique continuation
                prefix = cfg.shared_prefix
                prefix_tokens = len(prefix) // int(_CHARS_PER_TOKEN)
                remaining_tokens = max(16, cfg.input_tokens - prefix_tokens)
                continuation = self._generate_prompt(remaining_tokens)
                prompt = f"{prefix} {continuation}"
                approx_input = cfg.input_tokens
            else:
                prompt = self._generate_prompt(cfg.input_tokens)
                approx_input = cfg.input_tokens

            req = BenchmarkRequest(
                request_id=self._make_request_id(i),
                prompt=prompt,
                max_tokens=cfg.output_tokens,
                approx_input_tokens=approx_input,
                stream=cfg.stream,
            )
            requests.append(req)

        return requests

    @staticmethod
    def make_shared_prefix(approx_tokens: int = 64, seed: int = 0) -> str:
        """
        Generate a fixed shared prefix for KV-caching experiments.
        The prefix is deterministic given a seed.
        """
        rng = random.Random(seed)
        target_chars = int(approx_tokens * _CHARS_PER_TOKEN)
        words: list[str] = []
        char_count = 0
        while char_count < target_chars:
            word = rng.choice(_WORD_BANK)
            words.append(word)
            char_count += len(word) + 1
        prefix = " ".join(words)
        return "SYSTEM: " + prefix[0].upper() + prefix[1:]
