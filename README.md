# LLM Inference Serving Benchmark

A local framework for measuring how a [vLLM](https://docs.vllm.ai/) server behaves under concurrent load: time to first token, time per output token, end-to-end latency, throughput, and GPU memory.

This is a portfolio project by Sanjeev Kumar, a 2026 CS graduate, for software, AI/ML, and data roles. It is a benchmark harness. It does not train a model, and it does not ship measured results. Latency and throughput numbers appear only after you run it against a GPU and read the JSON it writes.

[![CI](https://github.com/Sanjeev2004/LLM-Inference-Serving-Benchmarking-System/actions/workflows/ci.yml/badge.svg)](https://github.com/Sanjeev2004/LLM-Inference-Serving-Benchmarking-System/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

The CI badge stays red until the workflow in `.github/workflows/ci.yml` has run on the default branch.

## Problem

A single sequential generation does not describe a serving system. Users arrive together, prompts vary in length, and the GPU splits memory between weights and a KV cache that grows with every token. The questions this harness is built to answer, once you have a GPU, are:

- How long until the first token, and how long until the response finishes?
- How does throughput and tail latency move as concurrency increases?
- How do prompt length, dtype, quantization, and prefix caching change latency and VRAM?

The client, metrics, and tests run on a laptop. The server under test is vLLM, which supplies PagedAttention and continuous batching. This repo measures that server. It does not reimplement it.

## What is implemented

- Async load generation with an `asyncio` semaphore, so concurrency means in-flight requests and not "launch everything at once".
- Streaming reads of `/v1/completions`. Time to first token is the first non-empty SSE chunk. When the server sends `usage`, token counts come from that object; otherwise they are counted from chunks.
- TTFT, TPOT, end-to-end latency, throughput, and p50/p95/p99 over successful requests. Timeouts are counted separately and stay out of the latency stats.
- YAML configs for a baseline run and sweeps of concurrency, context length, dtype, and quantization, plus a prefix-caching experiment.
- Optional NVML sampling of GPU utilization and VRAM while the run is in flight. With no NVIDIA driver, the monitor records nothing and the rest of the run still works.
- Aggregation to CSV and matplotlib figures. Plots are skipped when the CSV columns are missing. Nothing is drawn from hardcoded series.
- A `--dry-run` preflight that checks each config and prints an analytical memory estimate. The estimate is arithmetic from published model shapes, not a GPU measurement.
- Unit tests and a GitHub Actions workflow that lints and runs those tests. CI does not install vLLM and does not claim a GPU.

## Architecture

```
configs/*.yaml
      │
      ▼
preflight (optional, no server)     experiment runners
      │                                      │
      │                                      ▼
      │                            workload.py  ── prompts, fixed seed
      │                                      │
      │                                      ▼
      │                            client.py  ── semaphore + SSE stream
      │                                      │
      │                          ┌───────────┴────────────┐
      │                          ▼                        ▼
      │                    vLLM  /v1/completions     gpu_monitor.py
      │                    /health                   NVML samples
      │                          │                        │
      │                          └───────────┬────────────┘
      │                                      ▼
      │                               metrics.py
      │                          TTFT, TPOT, E2E, percentiles
      │                                      │
      ▼                                      ▼
 analytical estimate                 results/raw/*.json
 (not a measurement)                        │
                                            ▼
                                 analyze_results.py → CSV
                                            │
                                            ▼
                                   plot_results.py → PNG
```

vLLM runs as a separate process. The benchmark client only speaks HTTP.

## Tech stack

| Piece | Role |
| --- | --- |
| Python 3.10+ | Language. CI runs 3.12. |
| httpx | Async streaming client |
| Typer, Rich, PyYAML, python-dotenv | CLI, config, local env |
| Pydantic | Server config validation |
| NumPy, pandas, matplotlib | Metrics, CSV, plots |
| nvidia-ml-py | NVML bindings for GPU samples |
| pytest, respx, ruff | Tests and lint |
| vLLM 0.5.4, PyTorch | Optional. The server under test. Not installed in CI. |

## Layout

```
benchmark/          client, workload, metrics, preflight, CLI
configs/            one YAML per experiment
server/             vLLM launch script and typed server config
profiling/          NVML monitor and memory formulas
experiments/        sweeps that call the same client
analysis/           JSON → CSV and CSV → PNG
tests/              no GPU required
results/            gitignored output
```

## Setup

CPU path, enough to lint, test, and dry-run:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pip install -e . --no-deps
cp .env.example .env
pytest
ruff check .
ruff format --check .
```

`make install`, `make test`, and `make lint` do the same thing when `make` is available.

GPU path, only when you want real numbers. Versions match what this repo was written against. CI never runs these commands.

```bash
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
pip install vllm==0.5.4
pip install -r requirements-gpu.txt
```

Use a CUDA wheel that matches your driver if cu121 does not. `make install-gpu` prints these commands and does not run them.

Copy `.env.example` to `.env` for local settings. `.env` is gitignored. Leave `HUGGING_FACE_HUB_TOKEN` empty for public models such as `facebook/opt-125m`. The launch script reads `MODEL`, `DTYPE`, `PORT`, and `ENABLE_PREFIX_CACHING` from the environment or from `.env`. The benchmark client sends the `model` field from the YAML. If those two names differ, `--dry-run` warns you.

## Usage

Validate every shipped config without a server:

```bash
python benchmark/run_benchmark.py --config configs/baseline.yaml --dry-run
make dry-run
```

The dry-run prints a weight and KV-cache estimate for OPT-125M. For fp16 that is `125e6 * 2` bytes of weights and `2 * 12 * 12 * 64 * 2` bytes of KV cache per token. Those are published shapes and the formulas in `profiling/memory_profiler.py`. They are not measurements.

Start the server, then benchmark it:

```bash
bash server/launch_vllm.sh
# in another shell, after /health returns 200
python benchmark/run_benchmark.py --config configs/baseline.yaml
```

Other entry points:

```bash
python benchmark/run_benchmark.py --config configs/baseline.yaml --concurrency 4
python experiments/concurrency.py --config configs/concurrency.yaml
python experiments/context_length.py --config configs/context_length.yaml
python experiments/precision.py --config configs/precision.yaml --manage-server
python experiments/quantization.py --config configs/quantization.yaml
python experiments/caching.py --manage-server
ENABLE_PREFIX_CACHING=true bash server/launch_vllm.sh
```

`--manage-server` starts and stops vLLM itself. It needs vLLM and a GPU. Server logs go to `logs/` so the process cannot block on a full stdout pipe.

`request_rate` in the YAML files is ignored. The client sends at the maximum rate the semaphore allows. Temperature defaults to 0 so sampling is greedy and runs are comparable.

After a real run:

```bash
python analysis/analyze_results.py --input results/raw --output results/processed
python analysis/plot_results.py --input results/processed --output results/plots
```

Raw JSON, processed CSV, and plot PNG files are gitignored.

## Metrics

Defined in `benchmark/metrics.py` and covered by unit tests.

| Metric | Definition |
| --- | --- |
| TTFT | `t_first_token - t_start` |
| TPOT | `(t_end - t_first_token) / (n_output_tokens - 1)`, only when at least two output tokens were produced |
| E2E | `t_end - t_start` |
| Throughput | successful requests, or output tokens, divided by wall time |
| p50, p95, p99 | NumPy percentiles of the successful requests |

Failed requests, including timeouts, are excluded from latency percentiles. `n_timeout` counts timeouts and is included in `n_failed`.

## Tests

```bash
pytest tests/ -v --tb=short
```

The tests mock HTTP, check the metric formulas, validate the shipped YAML, and write a plot from a two-row frame. They do not talk to vLLM. GitHub Actions runs `ruff check`, `ruff format --check`, `pytest`, and `bash -n server/launch_vllm.sh` on Ubuntu with Python 3.12.

## Results

No benchmark has been run in this repository. There is no results table because publishing one would invent numbers. After you run the commands above on a GPU, the source of truth is `results/raw/*.json`. Each file stores the config, the environment block from `get_environment_info()`, the summary, and per-request timings. Put the machine, driver, and measured figures in this README yourself, copied from those files.

## Limitations

- One GPU. Tensor parallelism is accepted by the server config and is not part of the sweeps.
- The default model is OPT-125M so a small GPU can load it. A 7B-class model will show different bottlenecks.
- Output quality is not scored. The quantization experiment can save greedy samples for a person to read.
- Arrival is max-rate, not Poisson. `request_rate` does not change the client.
- Token counts prefer the server `usage` field. Without it, counts follow SSE chunks, which are not guaranteed to be one token each.
- The KV-cache printout ignores vLLM's reserved cache pool, paging, and prefix sharing. It is a lower-bound sketch of weights plus KV bytes.
- vLLM 0.5.4 is the version the launch notes target. Newer servers can change flags.
- The Docker image is `nvcr.io/nvidia/pytorch:24.05-py3` (Python 3.10). It is not built in CI.

## Future work

- A real arrival process, with the rate field actually applied.
- More than one model in the same sweep, on hardware that can hold them.
- Tensor-parallel runs.
- A quality check beside the latency check.
- Keeping the GPU install in CI only if a runner with a GPU exists. This repo does not have one.

## License

MIT. See [LICENSE](LICENSE).
