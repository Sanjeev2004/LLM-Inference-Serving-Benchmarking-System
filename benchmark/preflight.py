"""
benchmark/preflight.py
======================
Validate an experiment config before any request is sent.

`python benchmark/run_benchmark.py --config ... --dry-run` uses this module.
It checks the YAML against the same server schema the launcher builds, rejects
prompts that cannot fit in max_model_len, and prints an analytical memory
estimate.

The byte figures come from published model shapes and the formulas in
profiling.memory_profiler. They are not measurements from a GPU.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field

from profiling.memory_profiler import (
    estimate_kv_cache_bytes_per_token,
    estimate_model_weight_bytes,
)
from server.server_config import ServerConfig

# Published architecture constants for models this repo knows how to estimate.
# OPT-125M config: hidden size 768, 12 layers, 12 heads, so head dim is 64.
# 125_000_000 is the nameplate size, not a parameter count taken from a checkpoint.
PUBLISHED_ARCHITECTURES: dict[str, dict[str, int | str]] = {
    "facebook/opt-125m": {
        "n_params": 125_000_000,
        "n_layers": 12,
        "n_heads": 12,
        "head_dim": 64,
        "note": (
            "Published OPT-125M shape (hidden 768, 12 layers, 12 heads). "
            "The parameter count is the nameplate 125M, not a counted checkpoint."
        ),
    },
}

_ARCH_KEYS = ("n_params", "n_layers", "n_heads", "head_dim")


@dataclass
class PreflightReport:
    """Human-readable preflight result. `errors` make the command exit non-zero."""

    lines: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def render(self) -> str:
        parts = list(self.lines)
        if self.warnings:
            parts.append("Warnings:")
            parts.extend(f"  - {warning}" for warning in self.warnings)
        else:
            parts.append("Warnings: none")
        if self.errors:
            parts.append("Errors:")
            parts.extend(f"  - {error}" for error in self.errors)
        else:
            parts.append("Errors: none")
        return "\n".join(parts)


def resolve_server_url(config: dict, override: str | None = None) -> str:
    """CLI override, then SERVER_URL from the environment, then the config port."""
    if override:
        return override
    env_url = os.environ.get("SERVER_URL", "").strip()
    if env_url:
        return env_url
    return f"http://localhost:{config.get('port', 8000)}"


def preflight(config: dict, server_url: str | None = None) -> PreflightReport:
    """Validate `config` and describe the run that would be launched."""
    report = PreflightReport()
    url = server_url or resolve_server_url(config)
    name = config.get("experiment_name") or config.get("experiment_tag") or "benchmark"
    report.lines.append(f"Preflight: {name}")
    report.lines.append(f"Server URL: {url}")
    report.lines.append("This check does not contact the server and does not read GPU counters.")

    configurations = config.get("configurations")
    if isinstance(configurations, list) and configurations:
        report.lines.append(f"Configurations: {len(configurations)}")
        for item in configurations:
            if not isinstance(item, dict):
                report.errors.append(f"configuration entry is not a mapping: {item!r}")
                continue
            label = str(item.get("name", "unnamed"))
            merged = {**config, **item}
            server_cfg = _validate_server(merged, label, report)
            if server_cfg is None:
                continue
            _check_lengths(label, merged, server_cfg.max_model_len, report)
            _estimate(label, merged, server_cfg, report)
        _common_warnings(config, report)
        return report

    server_cfg = _validate_server(config, "server", report)
    _describe_workload(config, report)
    if server_cfg is not None:
        _describe_sweeps(config, server_cfg, report)
        _estimate("run", config, server_cfg, report)
    _common_warnings(config, report)
    return report


def _validate_server(data: dict, label: str, report: PreflightReport) -> ServerConfig | None:
    try:
        return ServerConfig.from_dict(data)
    except Exception as exc:
        report.errors.append(f"{label}: invalid server config: {exc}")
        return None


def _describe_workload(config: dict, report: PreflightReport) -> None:
    num_requests = int(config.get("num_requests", 50))
    if num_requests < 0:
        report.errors.append("num_requests must be >= 0")
    temperature = float(config.get("temperature", 0.0))
    if temperature < 0:
        report.errors.append("temperature must be >= 0")
    report.lines.append(f"Model: {config.get('model', 'facebook/opt-125m')}")
    report.lines.append(f"dtype: {config.get('dtype', 'float16')}")
    report.lines.append(f"Requests: {num_requests}")
    report.lines.append(f"Temperature: {temperature}")
    if temperature == 0:
        report.lines.append("Sampling: greedy (temperature 0), so repeated runs stay comparable.")


def _describe_sweeps(config: dict, server_cfg: ServerConfig, report: PreflightReport) -> None:
    output_tokens = int(config.get("output_tokens", 128))
    levels = config.get("input_token_levels")
    if isinstance(levels, list) and levels:
        kept: list[int] = []
        for level in levels:
            if int(level) + output_tokens >= server_cfg.max_model_len:
                report.warnings.append(
                    f"input_tokens={level} is skipped at runtime because "
                    f"{level} + {output_tokens} >= max_model_len {server_cfg.max_model_len}"
                )
            else:
                kept.append(int(level))
        report.lines.append(f"Input token levels that fit: {kept}")
        if not kept:
            report.errors.append("no input_token_levels fit in max_model_len")
    else:
        _check_lengths("run", config, server_cfg.max_model_len, report)

    concurrency_levels = config.get("concurrency_levels")
    if isinstance(concurrency_levels, list) and concurrency_levels:
        for level in concurrency_levels:
            if int(level) < 1:
                report.errors.append(f"concurrency level must be >= 1, got {level}")
        report.lines.append(f"Concurrency levels: {concurrency_levels}")
    else:
        concurrency = int(config.get("concurrency", 1))
        if concurrency < 1:
            report.errors.append("concurrency must be >= 1")
        report.lines.append(f"Concurrency: {concurrency}")

    dtype_levels = config.get("dtype_levels")
    if isinstance(dtype_levels, list):
        report.lines.append(f"dtype levels: {dtype_levels}")
        for dtype in dtype_levels:
            try:
                # ServerConfig warns on bfloat16 at construction time. Preflight
                # records the same constraint below, without a stack warning.
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message="bfloat16 requires Ampere GPU",
                        category=RuntimeWarning,
                    )
                    ServerConfig.from_dict({**config, "dtype": dtype})
            except Exception as exc:
                report.errors.append(f"dtype {dtype}: {exc}")
            if dtype == "bfloat16":
                report.warnings.append(
                    "bfloat16 is skipped at runtime on GPUs with compute capability below 8.0"
                )


def _check_lengths(label: str, config: dict, max_model_len: int, report: PreflightReport) -> None:
    input_tokens = int(config.get("input_tokens", 128))
    output_tokens = int(config.get("output_tokens", 128))
    report.lines.append(
        f"{label}: input_tokens={input_tokens}, output_tokens={output_tokens}, "
        f"max_model_len={max_model_len}"
    )
    if input_tokens + output_tokens >= max_model_len:
        report.errors.append(
            f"{label}: input_tokens ({input_tokens}) + output_tokens ({output_tokens}) "
            f">= max_model_len ({max_model_len})"
        )


def _architecture(model: str, config: dict) -> dict[str, int | str] | None:
    published = PUBLISHED_ARCHITECTURES.get(model, {})
    merged: dict[str, int | str] = dict(published)
    for key in _ARCH_KEYS:
        if config.get(key) is not None:
            merged[key] = int(config[key])
    if not all(key in merged for key in _ARCH_KEYS):
        return None
    return merged


def _estimate(label: str, config: dict, server_cfg: ServerConfig, report: PreflightReport) -> None:
    arch = _architecture(server_cfg.model, config)
    if arch is None:
        report.warnings.append(
            f"{label}: no published architecture for {server_cfg.model}; "
            "memory estimate skipped. Set n_params, n_layers, n_heads, and head_dim to estimate."
        )
        return

    dtype = server_cfg.dtype if server_cfg.dtype != "auto" else "float16"
    weight_bytes = estimate_model_weight_bytes(int(arch["n_params"]), dtype)
    kv_per_token = estimate_kv_cache_bytes_per_token(
        n_layers=int(arch["n_layers"]),
        n_heads=int(arch["n_heads"]),
        head_dim=int(arch["head_dim"]),
        dtype=dtype,
    )
    input_levels = config.get("input_token_levels")
    if isinstance(input_levels, list) and input_levels:
        input_tokens = max(int(level) for level in input_levels)
        input_note = "the longest input length in the sweep"
    else:
        input_tokens = int(config.get("input_tokens", 128))
        input_note = "the configured input length"
    output_tokens = int(config.get("output_tokens", 128))
    concurrency_levels = config.get("concurrency_levels")
    if isinstance(concurrency_levels, list) and concurrency_levels:
        concurrency = max(int(level) for level in concurrency_levels)
        concurrency_note = f"the highest concurrency level ({concurrency})"
    else:
        concurrency = int(config.get("concurrency", 1))
        concurrency_note = f"concurrency {concurrency}"
    tokens_per_request = input_tokens + output_tokens
    kv_one = kv_per_token * tokens_per_request
    kv_batch = kv_one * max(concurrency, 1)

    report.lines.append(f"Analytical memory estimate for {label} (not a measurement):")
    note = arch.get("note")
    if note:
        report.lines.append(f"  Source: {note}")
    report.lines.append(
        f"  Weights at {dtype}: {weight_bytes} bytes ({weight_bytes / 1e9:.3f} GB), "
        f"using n_params * bytes_per_dtype."
    )
    report.lines.append(
        f"  KV cache per token: {kv_per_token} bytes "
        "(2 * n_layers * n_heads * head_dim * bytes_per_dtype)."
    )
    report.lines.append(
        f"  KV cache for one request of {tokens_per_request} tokens "
        f"({input_note} + {output_tokens} output tokens): "
        f"{kv_one} bytes ({kv_one / 1e9:.6f} GB)."
    )
    if concurrency == 1:
        report.lines.append(
            f"  KV cache for that one resident request ({concurrency_note}): "
            f"{kv_batch} bytes ({kv_batch / 1e9:.6f} GB)."
        )
    else:
        report.lines.append(
            f"  KV cache if {concurrency} such requests are resident together "
            f"({concurrency_note}): {kv_batch} bytes ({kv_batch / 1e9:.6f} GB)."
        )
    dtype_levels = config.get("dtype_levels")
    if isinstance(dtype_levels, list) and any(level != dtype for level in dtype_levels):
        report.lines.append(
            f"  The sweep also includes {dtype_levels}. float32 uses twice as many "
            "bytes per element as float16 or bfloat16. Scale the figures above; "
            "that scale is arithmetic, not a measurement."
        )
    report.lines.append(
        "  vLLM also reserves a cache pool from gpu_memory_utilization="
        f"{server_cfg.gpu_memory_utilization}. This estimate does not measure that pool."
    )


def _common_warnings(config: dict, report: PreflightReport) -> None:
    if config.get("request_rate") is not None:
        report.warnings.append(
            "request_rate is set but the client sends at the maximum rate. "
            "The value is not applied."
        )
    model = str(config.get("model", ""))
    env_model = os.environ.get("MODEL", "").strip()
    if model and env_model and env_model != model:
        report.warnings.append(
            f"MODEL in the environment is {env_model}, and the config model is {model}. "
            "The benchmark client sends the config model. server/launch_vllm.sh uses MODEL."
        )
