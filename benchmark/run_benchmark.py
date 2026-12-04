"""
benchmark/run_benchmark.py
==========================
CLI entrypoint for running a single benchmark against a running vLLM server.

Usage:
    python benchmark/run_benchmark.py --config configs/baseline.yaml
    python benchmark/run_benchmark.py --config configs/baseline.yaml --concurrency 8
    llm-bench --config configs/baseline.yaml   # if installed via pip

The server must already be running before invoking this script.
Use server/launch_vllm.sh to start the server.

Output:
    - JSON result file saved to results/raw/<tag>_<timestamp>.json
    - Rich table printed to terminal summarising key metrics

Design:
    - Imports BenchmarkClient, WorkloadGenerator, MetricsAggregator, GpuMonitor
    - Starts GPU monitor as a background thread before the run
    - Runs the async benchmark with asyncio.run()
    - Stops GPU monitor after the run
    - Merges GPU stats into BenchmarkSummary
    - Saves raw per-request results + summary to JSON
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import typer
import yaml
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from benchmark.client import BenchmarkClient
from benchmark.metrics import BenchmarkSummary, MetricsAggregator, RequestResult
from benchmark.preflight import preflight, resolve_server_url
from benchmark.workload import WorkloadConfig, WorkloadGenerator
from profiling.gpu_monitor import GpuMonitor
from server.server_config import get_environment_info

app = typer.Typer(
    name="llm-bench",
    help="LLM Inference Benchmarking — run against a live vLLM server.",
    add_completion=False,
)
console = Console()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("llm_bench")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _make_output_path(output_dir: str, tag: str) -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    return out / f"{tag}_{ts}.json"


def _print_summary(summary: BenchmarkSummary) -> None:
    """Print a rich terminal table of key metrics."""
    table = Table(title="Benchmark Summary", show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")

    def _fmt(val, unit="", decimals=2):
        if val is None:
            return "N/A"
        return f"{val:.{decimals}f}{unit}"

    table.add_row("Model", summary.model)
    table.add_row("dtype", summary.dtype)
    table.add_row("Concurrency", str(summary.concurrency))
    table.add_row("Requests total", str(summary.num_requests))
    table.add_row("Successful", str(summary.n_successful))
    table.add_row("Failed", str(summary.n_failed))
    table.add_row("─" * 20, "─" * 12)
    table.add_row("Wall time", _fmt(summary.total_wall_time_sec, "s"))
    table.add_row("Requests/sec", _fmt(summary.requests_per_sec))
    table.add_row("Output tokens/sec", _fmt(summary.output_tokens_per_sec))
    table.add_row("─" * 20, "─" * 12)
    table.add_row("TTFT mean", _fmt(summary.ttft_mean_ms, " ms"))
    table.add_row("TTFT p50", _fmt(summary.ttft_p50_ms, " ms"))
    table.add_row("TTFT p95", _fmt(summary.ttft_p95_ms, " ms"))
    table.add_row("TTFT p99", _fmt(summary.ttft_p99_ms, " ms"))
    table.add_row("─" * 20, "─" * 12)
    table.add_row("TPOT mean", _fmt(summary.tpot_mean_ms, " ms"))
    table.add_row("─" * 20, "─" * 12)
    table.add_row("E2E mean", _fmt(summary.e2e_mean_ms, " ms"))
    table.add_row("E2E p50", _fmt(summary.e2e_p50_ms, " ms"))
    table.add_row("E2E p95", _fmt(summary.e2e_p95_ms, " ms"))
    table.add_row("E2E p99", _fmt(summary.e2e_p99_ms, " ms"))
    table.add_row("─" * 20, "─" * 12)
    table.add_row("GPU util avg", _fmt(summary.gpu_util_mean_pct, "%"))
    table.add_row("GPU util peak", _fmt(summary.gpu_util_max_pct, "%"))
    table.add_row("VRAM avg", _fmt(summary.vram_mean_gb, " GB"))
    table.add_row("VRAM peak", _fmt(summary.vram_peak_gb, " GB"))

    console.print(table)


def _save_results(
    output_path: Path,
    summary: BenchmarkSummary,
    per_request: list[RequestResult],
    env_info: dict,
    config: dict,
) -> None:
    """Save full results to JSON."""
    payload = {
        "metadata": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "environment": env_info,
            "config": config,
        },
        "summary": summary.to_dict(),
        "per_request": [r.to_dict() for r in per_request],
    }
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    logger.info("Results saved to %s", output_path)


# ---------------------------------------------------------------------------
# Core benchmark function (async)
# ---------------------------------------------------------------------------


async def run_benchmark_async(
    config: dict,
    concurrency_override: int | None = None,
    num_requests_override: int | None = None,
    server_url_override: str | None = None,
) -> tuple[BenchmarkSummary, list[RequestResult]]:
    """
    Run one complete benchmark:
      1. Validate server is reachable.
      2. Start GPU monitor.
      3. Generate workload.
      4. Send requests with configured concurrency.
      5. Stop GPU monitor.
      6. Aggregate results.
      7. Return summary + per-request results.
    """
    load_dotenv()

    # -- Resolve configuration --
    concurrency = concurrency_override or config.get("concurrency", 1)
    num_requests = num_requests_override or config.get("num_requests", 50)
    input_tokens = config.get("input_tokens", 128)
    output_tokens = config.get("output_tokens", 128)
    random_seed = config.get("random_seed", 42)
    timeout = config.get("request_timeout_sec", 120.0)
    temperature = float(config.get("temperature", 0.0))
    server_url = resolve_server_url(config, server_url_override)
    model = config.get("model", "facebook/opt-125m")
    dtype = config.get("dtype", "float16")
    tag = config.get("experiment_tag", "benchmark")
    gpu_poll = config.get("gpu_poll_interval_sec", 0.5)
    server_ready_timeout = config.get("server_ready_timeout_sec", 300.0)

    if config.get("request_rate") is not None:
        logger.warning(
            "request_rate=%s is not applied. The client sends at the maximum rate.",
            config.get("request_rate"),
        )

    # -- Server health check --
    client = BenchmarkClient(
        base_url=server_url,
        concurrency=concurrency,
        timeout=timeout,
        model=model,
        temperature=temperature,
    )
    console.print(f"[cyan]Waiting for server at {server_url}...[/cyan]")
    ready = await client.wait_for_server(server_url, timeout_sec=server_ready_timeout)
    if not ready:
        raise RuntimeError(
            f"Server at {server_url} did not become healthy within {server_ready_timeout}s"
        )
    console.print("[green]Server is ready.[/green]")

    # -- Workload --
    shared_prefix, shared_prefix_ratio = _shared_prefix(config, random_seed)
    wl_config = WorkloadConfig(
        num_requests=num_requests,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        random_seed=random_seed,
        stream=True,
        shared_prefix=shared_prefix,
        shared_prefix_ratio=shared_prefix_ratio,
    )
    generator = WorkloadGenerator(wl_config)
    requests = generator.generate()
    console.print(
        f"[cyan]Generated {len(requests)} requests "
        f"(~{input_tokens} input tokens, {output_tokens} max output tokens)[/cyan]"
    )

    # -- GPU Monitor (background thread) --
    gpu_monitor = GpuMonitor(poll_interval_sec=gpu_poll)
    gpu_monitor.start()

    # -- Run benchmark --
    console.print(f"[cyan]Sending {num_requests} requests at concurrency={concurrency}...[/cyan]")

    completed = 0

    def _on_complete(result: RequestResult) -> None:
        nonlocal completed
        completed += 1
        status = "✓" if result.success else "✗"
        if completed % max(1, num_requests // 10) == 0:
            console.print(
                f"  {status} {completed}/{num_requests} "
                f"({'ok' if result.success else result.error_message})"
            )

    results, wall_time = await client.run(requests, progress_callback=_on_complete)

    # -- Stop GPU Monitor --
    gpu_monitor.stop()
    gpu_stats = gpu_monitor.get_stats()

    # -- Aggregate --
    agg = MetricsAggregator()
    summary_kwargs = {
        "experiment_tag": tag,
        "model": model,
        "dtype": dtype,
        "quantization": config.get("quantization"),
        "concurrency": concurrency,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "num_requests": num_requests,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    summary = agg.aggregate(results, wall_time, summary_kwargs)

    # -- Merge GPU stats --
    if gpu_stats:
        summary.gpu_util_mean_pct = gpu_stats.get("util_mean_pct")
        summary.gpu_util_max_pct = gpu_stats.get("util_max_pct")
        summary.vram_mean_gb = gpu_stats.get("vram_used_mean_gb")
        summary.vram_peak_gb = gpu_stats.get("vram_used_peak_gb")

    return summary, results


def _shared_prefix(config: dict, random_seed: int) -> tuple[str | None, float]:
    """Build the optional shared prefix described by the experiment config."""
    ratio = float(config.get("shared_prefix_ratio") or 0.0)
    prefix = config.get("shared_prefix")
    prefix_tokens = config.get("shared_prefix_tokens")
    if not prefix and prefix_tokens and ratio > 0:
        prefix = WorkloadGenerator.make_shared_prefix(
            approx_tokens=int(prefix_tokens),
            seed=int(config.get("random_seed", random_seed)),
        )
    if not prefix or ratio <= 0:
        return None, 0.0
    return str(prefix), ratio


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@app.command()
def main(
    config: Path = typer.Option(
        ...,
        "--config",
        "-c",
        help="Path to experiment YAML config file.",
        exists=True,
        file_okay=True,
        dir_okay=False,
    ),
    concurrency: int | None = typer.Option(
        None,
        "--concurrency",
        help="Override concurrency level from config.",
    ),
    num_requests: int | None = typer.Option(
        None,
        "--num-requests",
        help="Override number of requests from config.",
    ),
    server_url: str | None = typer.Option(
        None,
        "--server-url",
        help="Override server URL (default: http://localhost:8000).",
    ),
    output_dir: str | None = typer.Option(
        None,
        "--output-dir",
        help="Override output directory from config.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Validate the config and print an analytical memory estimate. Does not contact the server.",
    ),
) -> None:
    """
    Run a benchmark against a running vLLM server.

    The server must already be running before invoking this command.
    See server/launch_vllm.sh to start the server.

    Pass --dry-run to validate the config without a server or a GPU.
    """
    load_dotenv()
    cfg = _load_config(config)

    if dry_run:
        report = preflight(cfg, server_url=resolve_server_url(cfg, server_url))
        console.print(report.render())
        if not report.ok:
            raise typer.Exit(code=1)
        return

    env_info = get_environment_info()

    console.print("\n[bold]LLM Inference Benchmark[/bold]")
    console.print(f"Config:     {config}")
    console.print(f"GPU:        {env_info.get('gpu_name', 'N/A')}")
    console.print(f"PyTorch:    {env_info.get('pytorch_version', 'N/A')}")
    console.print(f"vLLM:       {env_info.get('vllm_version', 'N/A')}")
    console.print()

    try:
        summary, results = asyncio.run(
            run_benchmark_async(
                config=cfg,
                concurrency_override=concurrency,
                num_requests_override=num_requests,
                server_url_override=server_url,
            )
        )
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    _print_summary(summary)

    # Save results
    out_dir = output_dir or cfg.get("output_dir", "results/raw")
    tag = cfg.get("experiment_tag", "benchmark")
    if concurrency:
        tag = f"{tag}_c{concurrency}"

    out_path = _make_output_path(out_dir, tag)
    _save_results(out_path, summary, results, env_info, cfg)

    # Exit non-zero if too many failures
    failure_rate = summary.n_failed / max(1, summary.num_requests)
    if failure_rate > 0.1:
        console.print(
            f"[yellow]Warning: {summary.n_failed}/{summary.num_requests} requests failed "
            f"({failure_rate:.1%})[/yellow]"
        )
    if failure_rate > 0.5:
        sys.exit(1)


if __name__ == "__main__":
    app()
