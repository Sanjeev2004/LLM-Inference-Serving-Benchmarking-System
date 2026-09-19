# ==============================================================================
# Makefile — convenience shortcuts for common operations
#
# Usage (on Linux/macOS/WSL):
#   make install      Install all dependencies into active virtualenv
#   make test         Run the full test suite (no GPU required)
#   make test-fast    Run tests, stop on first failure
#   make lint         Run ruff linter
#   make format       Auto-format with ruff
#   make server       Start vLLM server with default config
#   make bench        Run baseline benchmark
#   make all-exps     Run all 5 experiments sequentially
#   make analyze      Aggregate raw results into CSV
#   make plot         Generate plots from CSV
#   make clean        Remove __pycache__, pytest artifacts
# ==============================================================================

PYTHON      := python3
VENV        := .venv
PIP         := $(VENV)/bin/pip
PYTEST      := $(VENV)/bin/pytest
RUFF        := $(VENV)/bin/ruff

# Default server URL
SERVER_URL  := http://localhost:8000

.PHONY: install test test-fast lint format server bench \
        exp-concurrency exp-context exp-precision exp-quantization exp-caching \
        all-exps analyze plot clean help

## ── Installation ─────────────────────────────────────────────────────────────

install:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
	$(PIP) install vllm==0.5.4
	$(PIP) install -r requirements.txt
	$(PIP) install -e ".[dev]"
	@echo "\n✅  Install complete. Activate with: source $(VENV)/bin/activate"

## ── Tests ────────────────────────────────────────────────────────────────────

test:
	$(PYTEST) tests/ -v --tb=short

test-fast:
	$(PYTEST) tests/ -x -v --tb=short

test-no-gpu:
	$(PYTEST) tests/ -v --tb=short -m "not gpu and not integration"

## ── Code quality ─────────────────────────────────────────────────────────────

lint:
	$(RUFF) check .

format:
	$(RUFF) format .

## ── Server ───────────────────────────────────────────────────────────────────

server:
	bash server/launch_vllm.sh

server-int8:
	MODEL=facebook/opt-125m QUANTIZATION=bitsandbytes bash server/launch_vllm.sh

server-cache:
	ENABLE_PREFIX_CACHING=true bash server/launch_vllm.sh

## ── Benchmarks ───────────────────────────────────────────────────────────────

bench:
	$(PYTHON) benchmark/run_benchmark.py --config configs/baseline.yaml

bench-c4:
	$(PYTHON) benchmark/run_benchmark.py --config configs/baseline.yaml --concurrency 4

bench-c8:
	$(PYTHON) benchmark/run_benchmark.py --config configs/baseline.yaml --concurrency 8

## ── Experiments ──────────────────────────────────────────────────────────────

exp-concurrency:
	$(PYTHON) experiments/concurrency.py --config configs/concurrency.yaml

exp-context:
	$(PYTHON) experiments/context_length.py --config configs/context_length.yaml

exp-precision:
	$(PYTHON) experiments/precision.py --config configs/precision.yaml --manage-server

exp-quantization:
	$(PYTHON) experiments/quantization.py --config configs/quantization.yaml

exp-caching:
	$(PYTHON) experiments/caching.py --manage-server

all-exps: exp-concurrency exp-context exp-precision exp-quantization exp-caching
	@echo "\n✅  All experiments complete."

## ── Analysis ─────────────────────────────────────────────────────────────────

analyze:
	$(PYTHON) analysis/analyze_results.py

plot:
	$(PYTHON) analysis/plot_results.py

## ── Cleanup ──────────────────────────────────────────────────────────────────

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache .ruff_cache dist *.egg-info

## ── Help ─────────────────────────────────────────────────────────────────────

help:
	@echo "LLM Inference Benchmark — available targets:"
	@echo ""
	@echo "  make install         Install all dependencies"
	@echo "  make test            Run unit tests (no GPU required)"
	@echo "  make lint            Run ruff linter"
	@echo "  make format          Auto-format code"
	@echo ""
	@echo "  make server          Start vLLM server (default model)"
	@echo "  make bench           Run baseline benchmark"
	@echo ""
	@echo "  make exp-concurrency Run concurrency sweep experiment"
	@echo "  make exp-context     Run context length sweep"
	@echo "  make exp-precision   Run FP32/FP16/BF16 comparison"
	@echo "  make exp-quantization Run quantization comparison"
	@echo "  make exp-caching     Run prefix caching experiment"
	@echo "  make all-exps        Run all 5 experiments"
	@echo ""
	@echo "  make analyze         Aggregate results into CSV"
	@echo "  make plot            Generate plots from CSV"
	@echo "  make clean           Remove build artifacts"
