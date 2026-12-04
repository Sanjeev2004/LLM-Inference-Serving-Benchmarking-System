# ==============================================================================
# Dockerfile
#
# Base image: nvcr.io/nvidia/pytorch:24.05-py3
#   CUDA 12.4, cuDNN 9, Python 3.10, PyTorch 2.3.
#   This image is not built in CI. GitHub Actions tests the client on Python 3.12.
#
# Requirements:
#   - Docker >= 24.0
#   - NVIDIA Container Toolkit on the host
#   - A host driver that matches this image's CUDA build
#   - Run with: --gpus all
#
# Build:
#   docker build -t llm-bench:latest .
#
# Run benchmark client (against external server):
#   docker run --gpus all --rm \
#     -v $(pwd)/results:/workspace/results \
#     -e SERVER_URL=http://host.docker.internal:8000 \
#     llm-bench:latest \
#     python benchmark/run_benchmark.py --config configs/baseline.yaml \
#       --server-url $SERVER_URL
#
# Run vLLM server + client in same container (dev only):
#   docker run --gpus all --rm -p 8000:8000 \
#     -v ~/.cache/huggingface:/root/.cache/huggingface \
#     llm-bench:latest bash server/launch_vllm.sh
# ==============================================================================

FROM nvcr.io/nvidia/pytorch:24.05-py3

LABEL maintainer="Sanjeev"
LABEL description="LLM Inference & Serving Benchmarking System"
LABEL version="0.1.0"

# ---------------------------------------------------------------------------
# System packages
# ---------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl git wget vim htop \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# Working directory
# ---------------------------------------------------------------------------
WORKDIR /workspace

# ---------------------------------------------------------------------------
# Python dependencies (layer-cached)
# ---------------------------------------------------------------------------
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip

# vLLM first — complex CUDA deps, pinned to avoid API breakage
RUN pip install --no-cache-dir vllm==0.5.4

RUN pip install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------------------------
# Project source
# ---------------------------------------------------------------------------
COPY . .
RUN pip install --no-cache-dir -e ".[dev]"

# ---------------------------------------------------------------------------
# Result directories
# ---------------------------------------------------------------------------
RUN mkdir -p results/raw results/processed results/plots

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV HF_HOME=/root/.cache/huggingface
ENV TOKENIZERS_PARALLELISM=false

CMD ["python", "benchmark/run_benchmark.py", "--help"]
