"""
profiling/memory_profiler.py
============================
VRAM event detection and OOM debugging utilities.

This module provides:
  1. MemorySnapshot  — point-in-time VRAM state from NVML.
  2. MemoryProfiler  — takes snapshots before/after events and computes deltas.
  3. OOM detection   — checks if a server failure is consistent with OOM.
  4. VRAM budget estimation — estimate KV cache size from model config.

CUDA OOM Contributors (for debugging/documentation):
  1. Model weights:
       weight_bytes = n_params * bytes_per_dtype
       e.g., OPT-125M fp16: 125e6 * 2 = ~250 MB

  2. KV cache per layer per token:
       kv_bytes_per_token = 2 * n_layers * n_heads * head_dim * bytes_per_dtype
       The factor 2 is for K and V tensors.
       For a batch of B sequences each of length L:
         total_kv = kv_bytes_per_token * B * L

  3. Activations:
       Roughly proportional to batch_size * seq_len * hidden_dim * bytes_per_dtype
       per layer (freed after each layer's forward pass, so peak is O(1 layer)).

  4. CUDA runtime and cuDNN workspaces:
       Typically 200 MB - 1 GB depending on operations and driver version.

  5. Fragmentation:
       PyTorch/CUDA allocators may hold freed memory in caches rather than
       returning it to the OS. nvidia-smi may show higher usage than torch.
"""

from __future__ import annotations

import contextlib
import logging
import time
from dataclasses import dataclass

logger = logging.getLogger(__name__)

try:
    import pynvml

    _PYNVML_AVAILABLE = True
except ImportError:
    _PYNVML_AVAILABLE = False


@dataclass
class MemorySnapshot:
    """A point-in-time snapshot of GPU VRAM state."""

    timestamp: float  # time.monotonic()
    label: str  # e.g., "before_run", "after_model_load"
    used_bytes: int = 0
    free_bytes: int = 0
    total_bytes: int = 0

    @property
    def used_gb(self) -> float:
        return self.used_bytes / 1e9

    @property
    def free_gb(self) -> float:
        return self.free_bytes / 1e9

    @property
    def total_gb(self) -> float:
        return self.total_bytes / 1e9

    @property
    def used_pct(self) -> float:
        if self.total_bytes == 0:
            return 0.0
        return 100.0 * self.used_bytes / self.total_bytes


@dataclass
class MemoryDelta:
    """Difference between two MemorySnapshot instances."""

    label_before: str
    label_after: str
    delta_used_bytes: int  # positive = more used, negative = freed
    delta_free_bytes: int

    @property
    def delta_used_gb(self) -> float:
        return self.delta_used_bytes / 1e9

    def __str__(self) -> str:
        sign = "+" if self.delta_used_bytes >= 0 else ""
        return (
            f"[{self.label_before} → {self.label_after}] "
            f"VRAM delta: {sign}{self.delta_used_gb:.3f} GB"
        )


class MemoryProfiler:
    """
    Takes NVML VRAM snapshots at labeled events and computes deltas.

    Usage:
        profiler = MemoryProfiler()
        profiler.snapshot("before_model_load")
        # ... load model ...
        profiler.snapshot("after_model_load")
        delta = profiler.delta("before_model_load", "after_model_load")
        print(delta)  # VRAM delta: +0.247 GB
    """

    def __init__(self, gpu_index: int = 0) -> None:
        self.gpu_index = gpu_index
        self._snapshots: dict[str, MemorySnapshot] = {}
        self._handle = None

        if _PYNVML_AVAILABLE:
            try:
                pynvml.nvmlInit()
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
            except Exception as e:
                logger.warning("MemoryProfiler could not initialize NVML: %s", e)

    def snapshot(self, label: str) -> MemorySnapshot | None:
        """
        Take a VRAM snapshot labeled with `label`.

        Returns:
            MemorySnapshot, or None if NVML is unavailable.
        """
        if self._handle is None:
            return None

        try:
            mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            snap = MemorySnapshot(
                timestamp=time.monotonic(),
                label=label,
                used_bytes=mem.used,
                free_bytes=mem.free,
                total_bytes=mem.total,
            )
            self._snapshots[label] = snap
            logger.debug(
                "VRAM snapshot [%s]: %.2f / %.2f GB used",
                label,
                snap.used_gb,
                snap.total_gb,
            )
            return snap
        except Exception as e:
            logger.error("Failed to take VRAM snapshot '%s': %s", label, e)
            return None

    def delta(self, label_before: str, label_after: str) -> MemoryDelta | None:
        """
        Compute VRAM delta between two labeled snapshots.

        Returns:
            MemoryDelta, or None if either snapshot is missing.
        """
        before = self._snapshots.get(label_before)
        after = self._snapshots.get(label_after)
        if before is None or after is None:
            missing = [
                label
                for label, snap in [(label_before, before), (label_after, after)]
                if snap is None
            ]
            logger.warning("Missing snapshots for delta: %s", missing)
            return None

        return MemoryDelta(
            label_before=label_before,
            label_after=label_after,
            delta_used_bytes=after.used_bytes - before.used_bytes,
            delta_free_bytes=after.free_bytes - before.free_bytes,
        )

    def get_all_snapshots(self) -> list[MemorySnapshot]:
        return list(self._snapshots.values())

    def report(self) -> str:
        """Print a human-readable report of all snapshots."""
        lines = ["Memory Profile Report", "=" * 40]
        for label, snap in self._snapshots.items():
            lines.append(
                f"  [{label}] {snap.used_gb:.3f} / {snap.total_gb:.3f} GB ({snap.used_pct:.1f}%)"
            )
        return "\n".join(lines)

    def __del__(self):
        if _PYNVML_AVAILABLE:
            with contextlib.suppress(Exception):
                pynvml.nvmlShutdown()


# ---------------------------------------------------------------------------
# VRAM budget estimation (model-config based)
# ---------------------------------------------------------------------------


def estimate_model_weight_bytes(n_params: int, dtype: str) -> int:
    """
    Estimate GPU memory used by model weights.

    Formula:
        weight_bytes = n_params * bytes_per_element

    Args:
        n_params: Number of model parameters (e.g., 125_000_000 for OPT-125M).
        dtype:    Tensor dtype ('float32', 'float16', 'bfloat16').

    Returns:
        Estimated weight memory in bytes.
    """
    dtype_bytes = {"float32": 4, "float16": 2, "bfloat16": 2, "int8": 1, "int4": 0.5}
    bpe = dtype_bytes.get(dtype, 2)
    return int(n_params * bpe)


def estimate_kv_cache_bytes_per_token(
    n_layers: int,
    n_heads: int,
    head_dim: int,
    dtype: str,
) -> int:
    """
    Estimate KV cache memory consumption per sequence token.

    Formula:
        kv_per_token = 2 * n_layers * n_heads * head_dim * bytes_per_dtype

    The factor 2 accounts for both the K (key) and V (value) tensors.
    Each transformer layer stores a K and V tensor for every token in the
    current context window (for autoregressive generation).

    For a batch of B sequences each with L tokens:
        total_kv = kv_per_token * B * L

    Args:
        n_layers:  Number of transformer layers.
        n_heads:   Number of attention heads.
        head_dim:  Dimension per attention head (hidden_dim / n_heads).
        dtype:     Dtype of KV tensors.

    Returns:
        Bytes per token per sequence.
    """
    dtype_bytes = {"float32": 4, "float16": 2, "bfloat16": 2, "int8": 1}
    bpe = dtype_bytes.get(dtype, 2)
    return 2 * n_layers * n_heads * head_dim * bpe


def is_likely_oom_error(error_message: str | None) -> bool:
    """
    Heuristically determine if an error string indicates a CUDA OOM.

    Args:
        error_message: Error string from a failed request or process.

    Returns:
        True if the message contains OOM-related keywords.
    """
    if not error_message:
        return False
    oom_keywords = [
        "out of memory",
        "oom",
        "cuda error",
        "memory allocation",
        "cudamalloc",
        "insufficient memory",
        "cublas_status_alloc_failed",
    ]
    msg_lower = error_message.lower()
    return any(kw in msg_lower for kw in oom_keywords)
