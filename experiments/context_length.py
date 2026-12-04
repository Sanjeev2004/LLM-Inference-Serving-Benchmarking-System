"""
experiments/context_length.py
==============================
Experiment 2 — Input Context Length Sweep

Background:
    Transformer attention has O(n²) time complexity during the prefill phase,
    where n is the input sequence length. Longer prompts require more FLOPs
    to process before the first token is generated.

    Additionally, every token in the context must have a KV (key-value) tensor
    stored per transformer layer. This means VRAM consumption for the KV cache
    scales linearly with sequence length:

        KV memory per token = 2 × n_layers × n_heads × head_dim × bytes_per_dtype

    Therefore we expect:
      - TTFT to grow (super-linearly) with input length
      - TPOT to remain roughly constant (decode is independent of input length
        once the KV cache is built)
      - Peak VRAM to increase with input length

Hypothesis:
    TTFT grows with input token count. TPOT stays roughly constant.
    VRAM usage increases as KV cache grows.

Controlled variables:
    model, dtype, max_model_len, gpu_memory_utilization,
    concurrency, output_tokens, num_requests, random_seed

Variable:
    input_tokens — swept through input_token_levels in the config

NOTE: All input_token_levels must satisfy:
    input_tokens + output_tokens < max_model_len

The server does NOT restart between levels.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import typer
import yaml
from rich.console import Console
from rich.table import Table

from benchmark.metrics import BenchmarkSummary, format_metric
from benchmark.run_benchmark import _make_output_path, _save_results, run_benchmark_async
from server.server_config import get_environment_info

app = typer.Typer(add_completion=False)
console = Console()
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


@app.command()
def main(
    config: Path = typer.Option(
        "configs/context_length.yaml",
        "--config",
        "-c",
        exists=True,
    ),
    server_url: str | None = typer.Option(
        None,
        "--server-url",
        help="vLLM server base URL. Defaults to $SERVER_URL or http://localhost:<port>.",
    ),
    output_dir: str | None = typer.Option(None, "--output-dir"),
) -> None:
    """
    Run the context length sweep experiment.

    Benchmarks TTFT, E2E latency, throughput, and VRAM at increasing
    input sequence lengths, holding all other variables constant.
    """
    with open(config) as f:
        cfg = yaml.safe_load(f)

    env_info = get_environment_info()
    levels: list[int] = cfg.get("input_token_levels", [128, 256, 512, 1024, 1792])
    max_model_len: int = cfg.get("max_model_len", 2048)
    output_tokens: int = cfg.get("output_tokens", 128)
    out_dir = output_dir or cfg.get("output_dir", "results/raw")

    # Safety check: all levels must fit within the model's context window
    safe_levels = []
    for level in levels:
        if level + output_tokens >= max_model_len:
            console.print(
                f"[yellow]Skipping input_tokens={level}: "
                f"{level} + {output_tokens} >= max_model_len={max_model_len}[/yellow]"
            )
        else:
            safe_levels.append(level)

    if not safe_levels:
        console.print("[red]No valid input_token_levels after safety check. Aborting.[/red]")
        raise typer.Exit(1)

    console.print("\n[bold cyan]Experiment: Context Length Sweep[/bold cyan]")
    console.print(f"Input token levels: {safe_levels}")
    console.print(f"Output tokens (fixed): {output_tokens}")
    console.print(f"Concurrency (fixed): {cfg.get('concurrency', 4)}\n")

    summaries: list[BenchmarkSummary] = []

    for input_tokens in safe_levels:
        console.rule(f"[bold]Input tokens = {input_tokens}[/bold]")

        # Override input_tokens in a copy of cfg
        run_cfg = dict(cfg)
        run_cfg["input_tokens"] = input_tokens

        summary, results = asyncio.run(
            run_benchmark_async(
                config=run_cfg,
                server_url_override=server_url,
            )
        )
        summaries.append(summary)

        tag = f"{cfg.get('experiment_tag', 'context_length')}_in{input_tokens}"
        out_path = _make_output_path(out_dir, tag)
        _save_results(out_path, summary, results, env_info, run_cfg)

        console.print(
            f"  [green]Done[/green] in={input_tokens}: "
            f"TTFT={format_metric(summary.ttft_mean_ms)} ms | "
            f"E2E={format_metric(summary.e2e_mean_ms)} ms | "
            f"VRAM peak={format_metric(summary.vram_peak_gb, 2)} GB | "
            f"failed={summary.n_failed}"
        )

    _print_comparison_table(summaries, safe_levels)
    _save_processed_csv(summaries, out_dir, cfg.get("experiment_tag", "context_length"))


def _print_comparison_table(summaries: list[BenchmarkSummary], levels: list[int]) -> None:
    table = Table(title="Context Length Sweep — Summary", header_style="bold magenta")
    for col in [
        "Input Tokens",
        "TTFT mean (ms)",
        "TTFT p95 (ms)",
        "E2E mean (ms)",
        "Throughput (req/s)",
        "Peak VRAM (GB)",
        "Failed",
    ]:
        table.add_column(col, justify="right")

    def _f(v, dec=1):
        return f"{v:.{dec}f}" if v is not None else "N/A"

    for n, s in zip(levels, summaries, strict=True):
        table.add_row(
            str(n),
            _f(s.ttft_mean_ms),
            _f(s.ttft_p95_ms),
            _f(s.e2e_mean_ms),
            _f(s.requests_per_sec, 2),
            _f(s.vram_peak_gb, 2),
            str(s.n_failed),
        )
    console.print(table)


def _save_processed_csv(summaries, out_dir, tag):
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
