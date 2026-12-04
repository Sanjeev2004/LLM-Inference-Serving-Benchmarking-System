"""
experiments/caching.py
======================
Experiment 5 — KV / Prefix Caching

Background — What is a KV Cache?
---------------------------------
Transformers process sequences autoregressively: to generate token T+1,
the model needs the key (K) and value (V) tensors from all previous tokens.

Without caching, each decode step would re-compute K and V for the entire
context, making generation O(n²) in total. Instead, vLLM stores computed
K/V tensors after each step — the "KV cache" — so each new token only
requires ONE new K/V computation, making decode O(n) total.

This KV caching is always active during a single request's generation.
It is not what this experiment measures.

What is Prefix Caching?
-----------------------
Prefix caching (also called prompt caching or KV reuse) goes further:
if multiple requests share a common prompt prefix (e.g., a system prompt),
the KV tensors for that shared prefix are computed ONCE and reused across
ALL requests that share it.

Without prefix caching:
    Request A: compute K/V for [system_prompt + user_query_A] → generate
    Request B: compute K/V for [system_prompt + user_query_B] → generate
    (system_prompt prefill is computed TWICE)

With prefix caching:
    First request: compute K/V for system_prompt → cache it
    All subsequent requests: SKIP system_prompt prefill → use cached K/V
    Result: TTFT is dramatically lower for cache-hit requests

Memory implications:
    Prefix caching trades VRAM for latency. Cached K/V blocks consume
    GPU memory even when not in active use. Under memory pressure,
    vLLM evicts cached blocks (LRU policy).

vLLM implementation:
    vLLM uses PagedAttention — the KV cache is divided into fixed-size
    "pages" (like virtual memory pages). Prefix caching in vLLM (>= 0.4.0)
    allows these pages to be shared across requests via hash-based lookup.

    Flag: --enable-prefix-caching (vLLM >= 0.4.0)

Workload design:
    50% of requests use a shared prefix (simulates shared system prompt).
    50% use unique prompts (simulates fresh queries).

    With caching enabled, the 50% with shared prefix should show
    dramatically lower TTFT (cache hits). Unique prompts are unaffected.

Hypothesis:
    With prefix caching enabled and a repeated-prefix workload,
    TTFT for cache-hit requests will be significantly lower.
    Throughput may improve. VRAM usage will be slightly higher
    (caching overhead) but not dramatically so for small models.

Controlled variables:
    model, dtype, max_model_len, gpu_memory_utilization,
    input_tokens, output_tokens, concurrency, num_requests, random_seed

Variable:
    enable_prefix_caching (True / False)
    Server MUST be restarted between runs to clear any warm cache state.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from benchmark.client import BenchmarkClient
from benchmark.metrics import BenchmarkSummary, MetricsAggregator, format_metric
from benchmark.preflight import resolve_server_url
from benchmark.run_benchmark import _make_output_path, _save_results
from benchmark.workload import WorkloadConfig, WorkloadGenerator
from experiments.precision import _start_vllm_server, _stop_vllm_server
from profiling.gpu_monitor import GpuMonitor
from server.server_config import ServerConfig, get_environment_info

app = typer.Typer(add_completion=False)
console = Console()
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

# Default experiment parameters (can be overridden via config)
_DEFAULTS = {
    "model": "facebook/opt-125m",
    "dtype": "float16",
    "max_model_len": 2048,
    "gpu_memory_utilization": 0.85,
    "concurrency": 4,
    "num_requests": 100,
    "input_tokens": 256,
    "output_tokens": 64,
    "random_seed": 42,
    "shared_prefix_ratio": 0.5,
    "shared_prefix_tokens": 64,
    "request_timeout_sec": 180.0,
    "server_ready_timeout_sec": 300.0,
    "gpu_poll_interval_sec": 0.5,
    "output_dir": "results/raw",
    "experiment_tag": "caching",
}


async def _run_with_workload(
    cfg: dict,
    server_url: str,
    use_shared_prefix: bool,
) -> tuple[BenchmarkSummary, list]:
    """
    Run a benchmark with a workload that optionally uses a shared prefix.

    Args:
        cfg:              Experiment config dict.
        server_url:       vLLM server URL.
        use_shared_prefix: If True, 50% of requests share a common prefix.

    Returns:
        (BenchmarkSummary, per-request results)
    """
    # Build shared prefix if needed
    shared_prefix = None
    if use_shared_prefix:
        shared_prefix = WorkloadGenerator.make_shared_prefix(
            approx_tokens=cfg.get("shared_prefix_tokens", 64),
            seed=cfg.get("random_seed", 42),
        )
        console.print(
            f"  Shared prefix ({cfg.get('shared_prefix_tokens', 64)}≈ tokens): "
            f"[dim]{shared_prefix[:60]}...[/dim]"
        )

    wl_config = WorkloadConfig(
        num_requests=cfg.get("num_requests", 100),
        input_tokens=cfg.get("input_tokens", 256),
        output_tokens=cfg.get("output_tokens", 64),
        random_seed=cfg.get("random_seed", 42),
        stream=True,
        shared_prefix=shared_prefix,
        shared_prefix_ratio=cfg.get("shared_prefix_ratio", 0.5) if use_shared_prefix else 0.0,
    )

    generator = WorkloadGenerator(wl_config)
    requests = generator.generate()

    # Verify server
    client = BenchmarkClient(
        base_url=server_url,
        concurrency=cfg.get("concurrency", 4),
        timeout=cfg.get("request_timeout_sec", 180.0),
        model=cfg.get("model", "facebook/opt-125m"),
        temperature=float(cfg.get("temperature", 0.0)),
    )
    ready = await client.wait_for_server(
        server_url,
        timeout_sec=cfg.get("server_ready_timeout_sec", 300.0),
    )
    if not ready:
        raise RuntimeError(f"Server at {server_url} not ready")

    # GPU monitor
    gpu_monitor = GpuMonitor(poll_interval_sec=cfg.get("gpu_poll_interval_sec", 0.5))
    gpu_monitor.start()

    results, wall_time = await client.run(requests)

    gpu_monitor.stop()
    gpu_stats = gpu_monitor.get_stats()

    # Aggregate
    agg = MetricsAggregator()
    summary_kwargs = {
        "experiment_tag": cfg.get("experiment_tag", "caching"),
        "model": cfg.get("model", "facebook/opt-125m"),
        "dtype": cfg.get("dtype", "float16"),
        "concurrency": cfg.get("concurrency", 4),
        "input_tokens": cfg.get("input_tokens", 256),
        "output_tokens": cfg.get("output_tokens", 64),
        "num_requests": cfg.get("num_requests", 100),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    summary = agg.aggregate(results, wall_time, summary_kwargs)

    if gpu_stats:
        summary.gpu_util_mean_pct = gpu_stats.get("util_mean_pct")
        summary.gpu_util_max_pct = gpu_stats.get("util_max_pct")
        summary.vram_mean_gb = gpu_stats.get("vram_used_mean_gb")
        summary.vram_peak_gb = gpu_stats.get("vram_used_peak_gb")

    return summary, results


@app.command()
def main(
    model: str = typer.Option(_DEFAULTS["model"], "--model"),
    dtype: str = typer.Option(_DEFAULTS["dtype"], "--dtype"),
    max_model_len: int = typer.Option(_DEFAULTS["max_model_len"], "--max-model-len"),
    gpu_memory_utilization: float = typer.Option(
        _DEFAULTS["gpu_memory_utilization"], "--gpu-mem-util"
    ),
    concurrency: int = typer.Option(_DEFAULTS["concurrency"], "--concurrency"),
    num_requests: int = typer.Option(_DEFAULTS["num_requests"], "--num-requests"),
    input_tokens: int = typer.Option(_DEFAULTS["input_tokens"], "--input-tokens"),
    output_tokens: int = typer.Option(_DEFAULTS["output_tokens"], "--output-tokens"),
    shared_prefix_ratio: float = typer.Option(
        _DEFAULTS["shared_prefix_ratio"],
        "--prefix-ratio",
        help="Fraction of requests using the shared prefix.",
    ),
    output_dir: str = typer.Option(_DEFAULTS["output_dir"], "--output-dir"),
    manage_server: bool = typer.Option(
        False,
        "--manage-server",
        help="Start/stop vLLM server for each caching configuration.",
    ),
    server_url: str | None = typer.Option(
        None,
        "--server-url",
        help="vLLM server base URL when --manage-server is not set.",
    ),
) -> None:
    """
    Run the prefix caching experiment.

    Compares TTFT and throughput with prefix caching enabled vs disabled,
    using a workload where a portion of requests share a common prompt prefix.

    Use --manage-server to start/stop vLLM automatically for each config.
    """
    env_info = get_environment_info()

    cfg = {
        "model": model,
        "dtype": dtype,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "concurrency": concurrency,
        "num_requests": num_requests,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "shared_prefix_ratio": shared_prefix_ratio,
        "shared_prefix_tokens": 64,
        "request_timeout_sec": 180.0,
        "server_ready_timeout_sec": 300.0,
        "gpu_poll_interval_sec": 0.5,
        "output_dir": output_dir,
        "experiment_tag": "caching",
    }

    console.print("\n[bold cyan]Experiment: Prefix Caching[/bold cyan]")
    console.print(f"Model: {model} | dtype: {dtype}")
    console.print(
        f"Shared prefix ratio: {shared_prefix_ratio} ({int(shared_prefix_ratio * 100)}% of requests)"
    )
    console.print(f"Manage server: {manage_server}\n")

    summaries: list[BenchmarkSummary] = []
    labels: list[str] = []
    all_results = []

    for caching_enabled in [False, True]:
        label = "caching_enabled" if caching_enabled else "caching_disabled"
        console.rule(f"[bold]Prefix caching: {caching_enabled}[/bold]")

        proc = None
        try:
            if manage_server:
                server_cfg = ServerConfig(
                    model=model,
                    dtype=dtype,
                    max_model_len=max_model_len,
                    gpu_memory_utilization=gpu_memory_utilization,
                    enable_prefix_caching=caching_enabled,
                )
                proc = _start_vllm_server(server_cfg, timeout=300)
                url = server_cfg.base_url
            else:
                url = resolve_server_url(cfg, server_url)
                if caching_enabled:
                    console.print(
                        "[yellow]NOTE: --manage-server not set. "
                        "Ensure the server was started with --enable-prefix-caching "
                        "for the caching_enabled run.[/yellow]"
                    )
                else:
                    console.print(
                        "[yellow]NOTE: --manage-server not set. "
                        "Ensure the server was started WITHOUT --enable-prefix-caching "
                        "for the caching_disabled run.[/yellow]"
                    )

            summary, results = asyncio.run(
                _run_with_workload(
                    cfg=cfg,
                    server_url=url,
                    use_shared_prefix=True,
                )
            )
            summaries.append(summary)
            labels.append(label)
            all_results.append(results)

            tag = f"caching_{label}"
            out_path = _make_output_path(output_dir, tag)
            _save_results(out_path, summary, results, env_info, cfg)

            console.print(
                f"  [green]Done[/green] {label}: "
                f"TTFT p50={format_metric(summary.ttft_p50_ms)} ms | "
                f"TTFT p95={format_metric(summary.ttft_p95_ms)} ms | "
                f"{format_metric(summary.requests_per_sec, 2)} req/s"
            )

        except Exception as e:
            console.print(f"[red]{label} failed: {e}[/red]")
            logger.exception("Caching experiment failed for label=%s", label)
        finally:
            if proc is not None:
                _stop_vllm_server(proc)

    if len(summaries) == 2:
        _print_comparison_table(summaries, labels)
        _save_processed_csv(summaries, output_dir, "caching")
        _print_caching_explanation()


def _print_comparison_table(summaries, labels):
    table = Table(title="Prefix Caching Comparison", header_style="bold magenta")
    for col in [
        "Config",
        "TTFT p50 (ms)",
        "TTFT p95 (ms)",
        "TTFT p99 (ms)",
        "Throughput (req/s)",
        "VRAM peak (GB)",
        "Failed",
    ]:
        table.add_column(col, justify="right")

    def _f(v, dec=1):
        return f"{v:.{dec}f}" if v is not None else "N/A"

    for lb, s in zip(labels, summaries, strict=True):
        table.add_row(
            lb,
            _f(s.ttft_p50_ms),
            _f(s.ttft_p95_ms),
            _f(s.ttft_p99_ms),
            _f(s.requests_per_sec, 2),
            _f(s.vram_peak_gb, 2),
            str(s.n_failed),
        )
    console.print(table)


def _print_caching_explanation():
    console.print("\n[bold]Interpretation Guide[/bold]")
    console.print(
        "  - If prefix caching is effective, TTFT p50/p95 should be lower "
        "for the [caching_enabled] run.\n"
        "  - The magnitude of improvement depends on:\n"
        "      • the shared_prefix_ratio (higher = more cache hits)\n"
        "      • the prefix length relative to total input length\n"
        "      • GPU memory availability (cache eviction under pressure)\n"
        "  - If TTFT is identical, the prefix may be too short or "
        "the workload does not produce cache hits.\n"
        "  - VRAM may be slightly higher with caching enabled "
        "(cached K/V blocks held in memory)."
    )


def _save_processed_csv(summaries, out_dir, tag):
    import pandas as pd

    df = pd.DataFrame([s.to_dict() for s in summaries])
    proc_dir = Path(out_dir).parent / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = proc_dir / f"{tag}_summary_{ts}.csv"
    df.to_csv(out_path, index=False)
    console.print(f"[cyan]Processed CSV saved: {out_path}[/cyan]")


if __name__ == "__main__":
    app()
