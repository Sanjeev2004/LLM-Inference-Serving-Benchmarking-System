"""
profiling/gpu_monitor.py
========================
Background GPU polling using pynvml (NVML Python bindings).

Design
------
- Runs in a daemon thread alongside the benchmark workload.
- Polls pynvml at a configurable interval (default: 500 ms).
- Records timestamped samples of GPU utilization and VRAM usage.
- Exposes get_stats() to retrieve aggregated metrics after the run.

Why NVML instead of torch.cuda?
--------------------------------
- pynvml polls the driver directly — no CUDA context needed.
- Works even when the monitored process is the vLLM server (a separate process).
- torch.cuda.memory_allocated() only reports the current process's allocation,
  not the total GPU usage (e.g., by the vLLM server).
- NVML reports system-level GPU utilization and memory, which is what we want
  when benchmarking a separate server process.

Metrics collected
-----------------
  gpu_utilization_pct:  GPU compute utilization (0-100)
  memory_used_bytes:    Currently used VRAM in bytes
  memory_total_bytes:   Total VRAM in bytes
  temperature_c:        GPU temperature (optional)
  power_w:              GPU power draw in watts (optional)
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

# Try to import pynvml — optional at import time, checked at start()
try:
    import pynvml

    _PYNVML_AVAILABLE = True
except ImportError:
    _PYNVML_AVAILABLE = False
    logger.warning(
        "pynvml not installed. GPU monitoring disabled. "
        "Install with: pip install pynvml"
    )


@dataclass
class GpuSample:
    """A single GPU metrics sample."""

    timestamp: float          # time.monotonic()
    utilization_pct: int      # 0-100
    memory_used_bytes: int
    memory_total_bytes: int
    temperature_c: Optional[int] = None
    power_w: Optional[float] = None

    @property
    def memory_used_gb(self) -> float:
        return self.memory_used_bytes / 1e9

    @property
    def memory_total_gb(self) -> float:
        return self.memory_total_bytes / 1e9

    @property
    def memory_used_pct(self) -> float:
        if self.memory_total_bytes == 0:
            return 0.0
        return 100.0 * self.memory_used_bytes / self.memory_total_bytes


class GpuMonitor:
    """
    Background thread that polls GPU metrics via NVML.

    Usage:
        monitor = GpuMonitor(poll_interval_sec=0.5)
        monitor.start()
        # ... run workload ...
        monitor.stop()
        stats = monitor.get_stats()
    """

    def __init__(
        self,
        gpu_index: int = 0,
        poll_interval_sec: float = 0.5,
    ) -> None:
        self.gpu_index = gpu_index
        self.poll_interval_sec = poll_interval_sec
        self._samples: list[GpuSample] = []
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._enabled = _PYNVML_AVAILABLE

    def start(self) -> None:
        """Start background polling thread."""
        if not self._enabled:
            logger.warning("GPU monitor disabled (pynvml not available).")
            return

        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode()
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            logger.info(
                "GPU monitor started: %s (%.1f GB VRAM total)",
                name,
                mem.total / 1e9,
            )
        except Exception as e:
            logger.error("Failed to initialize NVML: %s. GPU monitoring disabled.", e)
            self._enabled = False
            return

        self._stop_event.clear()
        self._samples.clear()
        self._thread = threading.Thread(
            target=self._poll_loop,
            name="gpu-monitor",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Signal the polling thread to stop and wait for it."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)

        if self._enabled:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass

        logger.info("GPU monitor stopped. Collected %d samples.", len(self._samples))

    def _poll_loop(self) -> None:
        """Main polling loop (runs in background thread)."""
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
        except Exception as e:
            logger.error("GPU monitor poll loop failed to init NVML: %s", e)
            return

        while not self._stop_event.is_set():
            try:
                sample = self._collect_sample(handle)
                with self._lock:
                    self._samples.append(sample)
            except Exception as e:
                logger.debug("GPU poll error: %s", e)

            self._stop_event.wait(timeout=self.poll_interval_sec)

    def _collect_sample(self, handle) -> GpuSample:
        """Collect one GPU sample from NVML handle."""
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)

        temp: Optional[int] = None
        power: Optional[float] = None

        try:
            temp = pynvml.nvmlDeviceGetTemperature(
                handle, pynvml.NVML_TEMPERATURE_GPU
            )
        except pynvml.NVMLError:
            pass

        try:
            power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0  # mW → W
        except pynvml.NVMLError:
            pass

        return GpuSample(
            timestamp=time.monotonic(),
            utilization_pct=util.gpu,
            memory_used_bytes=mem.used,
            memory_total_bytes=mem.total,
            temperature_c=temp,
            power_w=power,
        )

    def get_samples(self) -> list[GpuSample]:
        """Return a copy of collected samples."""
        with self._lock:
            return list(self._samples)

    def get_stats(self) -> dict:
        """
        Compute aggregate GPU statistics from collected samples.

        Returns:
            Dict with mean/max utilization and mean/peak VRAM usage.
            Empty dict if no samples were collected (e.g., pynvml unavailable).
        """
        samples = self.get_samples()
        if not samples:
            return {}

        utils = [s.utilization_pct for s in samples]
        vram_used = [s.memory_used_gb for s in samples]
        temps = [s.temperature_c for s in samples if s.temperature_c is not None]
        powers = [s.power_w for s in samples if s.power_w is not None]

        stats: dict = {
            "n_samples": len(samples),
            "poll_interval_sec": self.poll_interval_sec,
            # Utilization
            "util_mean_pct": sum(utils) / len(utils),
            "util_max_pct": max(utils),
            "util_min_pct": min(utils),
            # VRAM
            "vram_used_mean_gb": sum(vram_used) / len(vram_used),
            "vram_used_peak_gb": max(vram_used),
            "vram_used_min_gb": min(vram_used),
            "vram_total_gb": samples[0].memory_total_gb,
        }

        if temps:
            stats["temp_mean_c"] = sum(temps) / len(temps)
            stats["temp_max_c"] = max(temps)

        if powers:
            stats["power_mean_w"] = sum(powers) / len(powers)
            stats["power_max_w"] = max(powers)

        return stats

    def get_timestamped_series(self) -> list[dict]:
        """
        Return all samples as a list of dicts for time-series plotting.
        Each dict has: timestamp, utilization_pct, memory_used_gb, etc.
        """
        samples = self.get_samples()
        if not samples:
            return []

        t0 = samples[0].timestamp
        return [
            {
                "t_elapsed_sec": s.timestamp - t0,
                "utilization_pct": s.utilization_pct,
                "memory_used_gb": s.memory_used_gb,
                "memory_used_pct": s.memory_used_pct,
                "temperature_c": s.temperature_c,
                "power_w": s.power_w,
            }
            for s in samples
        ]
