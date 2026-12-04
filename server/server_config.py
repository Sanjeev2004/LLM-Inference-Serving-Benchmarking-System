"""
server/server_config.py
=======================
Configuration dataclass for the vLLM server.

Responsibilities:
  - Parse YAML configs into a typed, validated ServerConfig object.
  - Check GPU hardware capabilities (BF16 support, compute capability).
  - Detect installed vLLM version and warn about unsupported features.
  - Build the vLLM CLI argument list for subprocess launch.

This module does NOT start the server — that is done by launch_vllm.sh
or by experiments/*.py via subprocess. This module only builds and
validates configuration.
"""

from __future__ import annotations

import subprocess
import sys
import warnings
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# Pydantic config model
# ---------------------------------------------------------------------------


class ServerConfig(BaseModel):
    """
    Typed configuration for a vLLM OpenAI-compatible server instance.

    All fields map directly to vLLM CLI arguments where possible.
    Default values are chosen to be safe on hardware with >= 8 GB VRAM.
    """

    # Model
    model: str = Field(
        default="facebook/opt-125m",
        description="HuggingFace model ID or local path. Default fits on ~4 GB VRAM (fp16).",
    )

    # Inference dtype
    dtype: str = Field(
        default="float16",
        description="Tensor dtype: 'float32', 'float16', or 'bfloat16'.",
    )

    # Sequence length
    max_model_len: int = Field(
        default=2048,
        ge=128,
        description="Maximum sequence length (input + output tokens combined).",
    )

    # Memory
    gpu_memory_utilization: float = Field(
        default=0.85,
        ge=0.1,
        le=1.0,
        description="Fraction of GPU VRAM vLLM may allocate. Leave 10-15% for CUDA overhead.",
    )

    # Quantization
    quantization: str | None = Field(
        default=None,
        description="Quantization method: 'awq', 'gptq', 'bitsandbytes', or None.",
    )

    # Server
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000, ge=1024, le=65535)

    # Tensor parallelism (multi-GPU) — out of scope for v0.1, default=1
    tensor_parallel_size: int = Field(
        default=1,
        ge=1,
        description="Number of GPUs for tensor parallelism. Requires multiple GPUs.",
    )

    # Prefix caching
    enable_prefix_caching: bool = Field(
        default=False,
        description="Enable vLLM prefix/KV caching for shared prompt prefixes.",
    )

    # ---------------------------------------------------------------------------
    # Validators
    # ---------------------------------------------------------------------------

    @field_validator("dtype")
    @classmethod
    def validate_dtype(cls, v: str) -> str:
        allowed = {"float32", "float16", "bfloat16", "auto"}
        if v not in allowed:
            raise ValueError(f"dtype must be one of {allowed}, got '{v}'")
        return v

    @field_validator("quantization")
    @classmethod
    def validate_quantization(cls, v: str | None) -> str | None:
        if v is None:
            return v
        allowed = {"awq", "gptq", "bitsandbytes", "squeezellm"}
        if v.lower() not in allowed:
            raise ValueError(f"quantization must be one of {allowed} or null, got '{v}'")
        return v.lower()

    @model_validator(mode="after")
    def check_bf16_with_dtype(self) -> ServerConfig:
        """Warn (don't error) if bfloat16 is requested — hardware check happens at runtime."""
        if self.dtype == "bfloat16":
            warnings.warn(
                "bfloat16 requires Ampere GPU (compute capability >= 8.0). "
                "The server will error at startup if your GPU does not support it.",
                RuntimeWarning,
                stacklevel=2,
            )
        return self

    # ---------------------------------------------------------------------------
    # Factory methods
    # ---------------------------------------------------------------------------

    @classmethod
    def from_yaml(cls, path: str | Path) -> ServerConfig:
        """Load a ServerConfig from a YAML file."""
        with open(path) as f:
            data = yaml.safe_load(f)
        # YAML may contain extra benchmark keys (num_requests, etc.) — filter to model fields
        field_names = set(cls.model_fields.keys())
        server_data = {k: v for k, v in data.items() if k in field_names}
        return cls(**server_data)

    @classmethod
    def from_dict(cls, d: dict) -> ServerConfig:
        """Build from a plain dict (e.g. from experiment runner)."""
        field_names = set(cls.model_fields.keys())
        return cls(**{k: v for k, v in d.items() if k in field_names})

    # ---------------------------------------------------------------------------
    # vLLM CLI builder
    # ---------------------------------------------------------------------------

    def to_vllm_args(self) -> list[str]:
        """
        Convert this config to a list of CLI arguments for:
            python -m vllm.entrypoints.openai.api_server <args>

        Only includes arguments that differ from vLLM defaults to keep
        the command readable.
        """
        args: list[str] = [
            "--model",
            self.model,
            "--dtype",
            self.dtype,
            "--max-model-len",
            str(self.max_model_len),
            "--gpu-memory-utilization",
            str(self.gpu_memory_utilization),
            "--host",
            self.host,
            "--port",
            str(self.port),
        ]

        if self.tensor_parallel_size > 1:
            args += ["--tensor-parallel-size", str(self.tensor_parallel_size)]

        if self.quantization is not None:
            args += ["--quantization", self.quantization]

        if self.enable_prefix_caching:
            # NOTE: --enable-prefix-caching was added in vLLM 0.4.0.
            # For older versions this flag does not exist.
            vllm_ver = _get_vllm_version()
            if vllm_ver and vllm_ver >= (0, 4, 0):
                args.append("--enable-prefix-caching")
            else:
                warnings.warn(
                    f"enable_prefix_caching requested but vLLM version {vllm_ver} "
                    "may not support --enable-prefix-caching. Skipping flag.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        return args

    def to_launch_command(self) -> str:
        """Return the full launch command as a human-readable string."""
        vllm_args = self.to_vllm_args()
        parts = [sys.executable, "-m", "vllm.entrypoints.openai.api_server"] + vllm_args
        return " ".join(parts)

    @property
    def base_url(self) -> str:
        host = "localhost" if self.host == "0.0.0.0" else self.host
        return f"http://{host}:{self.port}"

    @property
    def health_url(self) -> str:
        return f"{self.base_url}/health"

    @property
    def completions_url(self) -> str:
        return f"{self.base_url}/v1/completions"


# ---------------------------------------------------------------------------
# GPU capability helpers
# ---------------------------------------------------------------------------


def get_gpu_compute_capability() -> tuple[int, int] | None:
    """
    Return the CUDA compute capability of GPU 0 as (major, minor).
    Returns None if PyTorch or CUDA is not available.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        cc = torch.cuda.get_device_capability(0)
        return cc  # type: ignore[return-value]
    except ImportError:
        return None


def supports_bfloat16() -> bool:
    """
    Return True if the primary GPU supports BF16 (Ampere+, compute >= 8.0).
    """
    cc = get_gpu_compute_capability()
    if cc is None:
        return False
    return cc[0] >= 8


def _get_vllm_version() -> tuple[int, ...] | None:
    """
    Return installed vLLM version as a tuple of ints, e.g. (0, 5, 4).
    Returns None if vLLM is not installed.
    """
    try:
        import vllm

        parts = vllm.__version__.split(".")
        return tuple(int(p) for p in parts if p.isdigit())
    except ImportError:
        return None


def get_environment_info() -> dict:
    """
    Collect reproducibility metadata: Python, PyTorch, vLLM, CUDA, GPU.
    Called at the start of every benchmark run and stored with results.
    """
    info: dict = {
        "python_version": sys.version,
    }

    try:
        import torch

        info["pytorch_version"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_count"] = torch.cuda.device_count()
            cc = torch.cuda.get_device_capability(0)
            info["gpu_compute_capability"] = f"{cc[0]}.{cc[1]}"
            mem = torch.cuda.get_device_properties(0).total_memory
            info["gpu_vram_total_gb"] = round(mem / 1e9, 2)
    except ImportError:
        info["pytorch_version"] = "not installed"

    vllm_ver = _get_vllm_version()
    info["vllm_version"] = ".".join(str(x) for x in vllm_ver) if vllm_ver else "not installed"

    try:
        result = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, timeout=5)
        # Extract version line
        for line in result.stdout.splitlines():
            if "release" in line.lower():
                info["cuda_version"] = line.strip()
                break
    except (FileNotFoundError, subprocess.TimeoutExpired):
        info["cuda_version"] = "nvcc not found"

    return info
