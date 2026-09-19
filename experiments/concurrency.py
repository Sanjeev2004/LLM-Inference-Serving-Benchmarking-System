"""
experiments/concurrency.py
==========================
Experiment 1 — Concurrency Sweep

Hypothesis:
    Increasing concurrency improves GPU utilization and throughput up to the
    point where the GPU is saturated. Beyond that point, requests queue,
    TTFT rises, and p99 latency increases while throughput plateaus.

Controlled variables (must NOT change between levels):
    model, dtype, max_model_len, gpu_memory_utilization,
    input_tokens, output_tokens, num_requests, random_seed

Variable:
    concurrency — swept through concurrency_levels in the config

Protocol:
    1. Verify server is healthy.
    2. For each concurrency level:
       a. Start GPU monitor.
       b. Run benchmark at this concurrency level.
       c. Stop GPU monitor.
       d. Aggregate results + GPU stats.
       e. Save JSON to results/raw/.
    3. Save a combined summary CSV to results/processed/.

The server does NOT restart between concurrency levels.
This is correct because the server config (model, dtype, etc.) does not change.

NOTE: We benchmark vLLM's serving infrastructure.
      We did NOT implement continuous batching — vLLM does.
      We implemented the benchmarking and profiling framework.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import typer
import yaml
from rich.console import Console
from rich.table import Table

from benchmark.client import BenchmarkClient
from benchmark.metrics import BenchmarkSummary, MetricsAggregator
from benchmark.run_benchmark import run_benchmark_async, _save_results, _make_output_path
from benchmark.workload import WorkloadConfig, WorkloadGenerator
from profiling.gpu_monitor import GpuMonitor
from server.server_config import get_environment_info

app = typer.Typer(add_completion=False)
console = Console()
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


@app.command()
def main(
    config: Path = typer.Option(
        "configs/concurrency.yaml", "--config", "-c",
        help="Path to concurrency experiment YAML config.",
        exists=True,
    ),
    server_url: str = typer.Option(
        "http://localhost:8000", "--server-url",
        help="vLLM server base URL.",
    ),
    output_dir: Optional[str] = typer.Option(
        None, "--output-dir",
        help="Override output directory from config.",
    ),
) -> None:
    """
    Run the concurrency sweep experiment.

    Sends benchmarks at each concurrency level defined in the config,
    holding all other variables constant. Saves one JSON per level.
    """
    with open(config) as f:
        cfg = yaml.safe_load(f)

    env_info = get_environment_info()
    levels: list[int] = cfg.get("concurrency_levels", [1, 2, 4, 8, 16, 32])
    out_dir = output_dir or cfg.get("output_dir", "results/raw")

    console.print(f"\n[bold cyan]Experiment: Concurrency Sweep[/bold cyan]")
    console.print(f"Levels: {levels}")
    console.print(f"Model:  {cfg.get('model')}")
    console.print(f"dtype:  {cfg.get('dtype')}")
    console.print(f"Input tokens:  {cfg.get('input_tokens')}")
    console.print(f"Output tokens: {cfg.get('output_tokens')}")
    console.print(f"Requests/level: {cfg.get('num_requests')}\n")

    summaries: list[BenchmarkSummary] = []

    for concurrency in levels:
        console.rule(f"[bold]Concurrency = {concurrency}[/bold]")

        summary, results = asyncio.run(
            run_benchmark_async(
                config=cfg,
                concurrency_override=concurrency,
                server_url_override=server_url,
            )
        )

        summaries.append(summary)

        # Save per-level JSON
        tag = f"{cfg.get('experiment_tag', 'concurrency')}_c{concurrency}"
        out_path = _make_output_path(out_dir, tag)
        _save_results(out_path, summary, results, env_info, cfg)

        console.print(
            f"  [green]Done[/green] c={concurrency}: "
            f"{summary.requests_per_sec:.2f} req/s | "
            f"TTFT p50={summary.ttft_p50_ms:.1f}ms | "
            f"E2E p95={summary.e2e_p95_ms:.1f}ms"
        )

    # Print comparison table
    _print_comparison_table(summaries, levels)

    # Save processed CSV
    _save_processed_csv(summaries, out_dir, cfg.get("experiment_tag", "concurrency"))


def _print_comparison_table(summaries: list[BenchmarkSummary], levels: list[int]) -> None:
    table = Table(title="Concurrency Sweep — Summary", header_style="bold magenta")
    cols = [
        "Concurrency", "Req/s", "TTFT p50 (ms)", "TTFT p95 (ms)",
        "E2E p95 (ms)", "E2E p99 (ms)", "GPU util %", "VRAM (GB)", "Failed"
    ]
    for col in cols:
        table.add_column(col, justify="right")

    def _f(v, dec=1): return f"{v:.{dec}f}" if v is not None else "N/A"

    for c, s in zip(levels, summaries):
        table.add_row(
            str(c),
            _f(s.requests_per_sec, 2),
            _f(s.ttft_p50_ms),
            _f(s.ttft_p95_ms),
            _f(s.e2e_p95_ms),
            _f(s.e2e_p99_ms),
            _f(s.gpu_util_mean_pct),
            _f(s.vram_peak_gb, 2),
            str(s.n_failed),
        )
    console.print(table)


def _save_processed_csv(
    summaries: list[BenchmarkSummary],
    out_dir: str,
    tag: str,
) -> None:
    import pandas as pd
    rows = [s.to_dict() for s in summaries]
    df = pd.DataFrame(rows)
    proc_dir = Path(out_dir).parent / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = proc_dir / f"{tag}_summary_{ts}.csv"
    df.to_csv(out_path, index=False)
    console.print(f"[cyan]Processed CSV saved: {out_path}[/cyan]")


if __name__ == "__main__":
    app()
