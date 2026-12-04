# Convenience targets.
#
#   make install     Create .venv and install the CPU client, tests, and linter
#   make test        Run the unit tests (no GPU, no vLLM server)
#   make lint        Ruff lint and format check
#   make dry-run     Validate configs and print analytical memory estimates
#   make install-gpu Print the extra GPU install commands (not run automatically)

PYTHON ?= python3
VENV   := .venv
# Expanded when a recipe runs, so `make install test` sees the venv just created.
PY = $(shell test -x $(VENV)/bin/python && echo $(VENV)/bin/python || echo $(PYTHON))

.PHONY: install install-gpu test test-fast lint format dry-run server server-cache \
        bench exp-concurrency exp-context exp-precision exp-quantization exp-caching \
        all-exps analyze plot clean help

install:
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/python -m pip install --upgrade pip
	$(VENV)/bin/python -m pip install -r requirements.txt -r requirements-dev.txt
	$(VENV)/bin/python -m pip install -e . --no-deps
	@echo "Install complete. Activate with: source $(VENV)/bin/activate"

install-gpu:
	@echo "GPU packages are optional and are not installed by 'make install' or CI."
	@echo "On a machine with a matching NVIDIA driver:"
	@echo "  pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121"
	@echo "  pip install vllm==0.5.4"
	@echo "  pip install -r requirements-gpu.txt"

test:
	$(PY) -m pytest tests/ -v --tb=short

test-fast:
	$(PY) -m pytest tests/ -x -q --tb=short

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:
	$(PY) -m ruff format .
	$(PY) -m ruff check --fix .

dry-run:
	$(PY) benchmark/run_benchmark.py --config configs/baseline.yaml --dry-run
	$(PY) benchmark/run_benchmark.py --config configs/concurrency.yaml --dry-run
	$(PY) benchmark/run_benchmark.py --config configs/context_length.yaml --dry-run
	$(PY) benchmark/run_benchmark.py --config configs/precision.yaml --dry-run
	$(PY) benchmark/run_benchmark.py --config configs/quantization.yaml --dry-run

server:
	bash server/launch_vllm.sh

server-cache:
	ENABLE_PREFIX_CACHING=true bash server/launch_vllm.sh

bench:
	$(PY) benchmark/run_benchmark.py --config configs/baseline.yaml

exp-concurrency:
	$(PY) experiments/concurrency.py --config configs/concurrency.yaml

exp-context:
	$(PY) experiments/context_length.py --config configs/context_length.yaml

exp-precision:
	$(PY) experiments/precision.py --config configs/precision.yaml --manage-server

exp-quantization:
	$(PY) experiments/quantization.py --config configs/quantization.yaml

exp-caching:
	$(PY) experiments/caching.py --manage-server

all-exps: exp-concurrency exp-context exp-precision exp-quantization exp-caching

analyze:
	$(PY) analysis/analyze_results.py

plot:
	$(PY) analysis/plot_results.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache .ruff_cache dist *.egg-info

help:
	@echo "LLM inference benchmark targets:"
	@echo "  make install       CPU client, tests, and linter"
	@echo "  make install-gpu   Print the optional GPU install commands"
	@echo "  make test          Unit tests, no GPU"
	@echo "  make lint          Ruff"
	@echo "  make dry-run       Validate every shipped config"
	@echo "  make server        Start vLLM (GPU required)"
	@echo "  make bench         Baseline benchmark against a running server"
	@echo "  make analyze       Aggregate results/raw into CSV"
	@echo "  make plot          Plot processed CSV files"
