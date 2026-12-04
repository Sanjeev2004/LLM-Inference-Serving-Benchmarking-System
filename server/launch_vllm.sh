#!/usr/bin/env bash
# ==============================================================================
# server/launch_vllm.sh
#
# Launch a vLLM OpenAI-compatible API server.
#
# Usage:
#   bash server/launch_vllm.sh [--model MODEL] [--dtype DTYPE] [--port PORT]
#   ENABLE_PREFIX_CACHING=true bash server/launch_vllm.sh
#
# All arguments are optional and override the defaults below.
# The process stays in the foreground. vLLM logs its own readiness; this
# script does not poll /health.
#
# A .env file in the repository root is sourced when present. Do not commit it.
#
# Requirements:
#   - vLLM installed in the active Python environment
#   - NVIDIA GPU with a driver that matches the installed CUDA build
#   - HF_HOME set if you want a non-default model cache location
# ==============================================================================

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "${ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${ROOT}/.env"
  set +a
fi

# ---------------------------------------------------------------------------
# Defaults (override via CLI args or environment variables)
# ---------------------------------------------------------------------------
MODEL="${MODEL:-facebook/opt-125m}"
DTYPE="${DTYPE:-float16}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-2048}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
QUANTIZATION="${QUANTIZATION:-}"    # empty = no quantization
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-false}"

# ---------------------------------------------------------------------------
# Parse CLI overrides
# ---------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)          MODEL="$2";         shift 2 ;;
    --dtype)          DTYPE="$2";         shift 2 ;;
    --max-model-len)  MAX_MODEL_LEN="$2"; shift 2 ;;
    --gpu-mem-util)   GPU_MEM_UTIL="$2";  shift 2 ;;
    --host)           HOST="$2";          shift 2 ;;
    --port)           PORT="$2";          shift 2 ;;
    --quantization)   QUANTIZATION="$2";  shift 2 ;;
    --enable-prefix-caching) ENABLE_PREFIX_CACHING=true; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

# ---------------------------------------------------------------------------
# Build vLLM command
# ---------------------------------------------------------------------------
CMD=(
  python -m vllm.entrypoints.openai.api_server
  --model         "$MODEL"
  --dtype         "$DTYPE"
  --max-model-len "$MAX_MODEL_LEN"
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --host          "$HOST"
  --port          "$PORT"
)

if [[ -n "$QUANTIZATION" ]]; then
  CMD+=(--quantization "$QUANTIZATION")
fi

case "${ENABLE_PREFIX_CACHING}" in
  1|true|TRUE|yes|YES)
    CMD+=(--enable-prefix-caching)
    ENABLE_PREFIX_CACHING="true"
    ;;
  *)
    ENABLE_PREFIX_CACHING="false"
    ;;
esac

# ---------------------------------------------------------------------------
# Print resolved configuration
# ---------------------------------------------------------------------------
echo "============================================================"
echo " vLLM Server Launch"
echo "============================================================"
echo "  Model            : $MODEL"
echo "  dtype            : $DTYPE"
echo "  Max model len    : $MAX_MODEL_LEN"
echo "  GPU mem util     : $GPU_MEM_UTIL"
echo "  Host:Port        : $HOST:$PORT"
echo "  Quantization     : ${QUANTIZATION:-none}"
echo "  Prefix caching   : ${ENABLE_PREFIX_CACHING}"
echo "  Command          : ${CMD[*]}"
echo "============================================================"

# ---------------------------------------------------------------------------
# Launch server (foreground — Ctrl+C to stop)
# ---------------------------------------------------------------------------
echo "[$(date -Is)] Starting vLLM server..."
exec "${CMD[@]}"
