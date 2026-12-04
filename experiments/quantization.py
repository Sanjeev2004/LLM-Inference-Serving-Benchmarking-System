"""
experiments/quantization.py
============================
Experiment 4 — Quantization Comparison

Background:
    Quantization reduces model weight precision from FP16/FP32 to lower-bit
    representations (INT8, INT4), reducing VRAM usage at the cost of potential
    quality loss and possible latency changes.

    We compare:
    - Baseline FP16 (no quantization)
    - BitsAndBytes dynamic INT8 (loaded at runtime, no separate checkpoint needed)
    - AWQ/GPTQ: require pre-quantized model checkpoints (commented out — configure
      a real checkpoint in configs/quantization.yaml to enable)

    IMPORTANT CAVEATS:
    1. Quantization does NOT always improve latency.
       On some GPUs, dequantization overhead can slow inference.
       We measure and report the actual trade-off — we don't claim improvement.

    2. Quantization may degrade output quality.
       We include human-inspectable quality_prompts to sanity-check outputs.
       These are NOT automated pass/fail tests — they require human review.

    3. BitsAndBytes INT8 requires GPU compute capability >= 7.5 (Turing+).
       It will be skipped automatically on older hardware.

    4. vLLM's quantization support varies across versions.
       BitsAndBytes via vLLM (0.5.x) may have limitations.
       This experiment gracefully skips unsupported configurations.

Protocol:
    For each configuration in the config, start a fresh vLLM server,
    run the benchmark, run quality prompts, stop the server.
    Configurations that fail to start are skipped and logged.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx
import typer
import yaml
from rich.console import Console
from rich.table import Table

from benchmark.metrics import BenchmarkSummary, format_metric
from benchmark.run_benchmark import _make_output_path, _save_results, run_benchmark_async
from experiments.precision import _start_vllm_server, _stop_vllm_server
from server.server_config import ServerConfig, get_environment_info

app = typer.Typer(add_completion=False)
console = Console()
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


async def _run_quality_prompts(
    base_url: str,
    model: str,
    prompts: list[str],
    timeout: float = 60.0,
) -> list[dict]:
    """
    Send quality sanity prompts and collect responses.

    Returns:
        List of dicts with prompt and response text.
    """
    results = []
    url = f"{base_url.rstrip('/')}/v1/completions"

    async with httpx.AsyncClient() as client:
        for prompt in prompts:
            payload = {
                "model": model,
                "prompt": prompt,
                "max_tokens": 64,
                "stream": False,
                "temperature": 0.0,  # greedy — deterministic for comparison
            }
            try:
                resp = await client.post(url, json=payload, timeout=timeout)
                if resp.status_code == 200:
                    data = resp.json()
                    text = data["choices"][0]["text"] if data.get("choices") else ""
                    results.append({"prompt": prompt, "response": text.strip(), "error": None})
                else:
                    results.append(
                        {"prompt": prompt, "response": None, "error": f"HTTP {resp.status_code}"}
                    )
            except Exception as e:
                results.append({"prompt": prompt, "response": None, "error": str(e)})

    return results


@app.command()
def main(
    config: Path = typer.Option(
        "configs/quantization.yaml",
        "--config",
        "-c",
        exists=True,
    ),
    output_dir: str | None = typer.Option(None, "--output-dir"),
) -> None:
    """
    Run the quantization comparison experiment.

    Starts a fresh vLLM server for each configuration, benchmarks it,
    runs quality sanity prompts, then stops the server.
    """
    with open(config) as f:
        cfg = yaml.safe_load(f)

    env_info = get_environment_info()
    configurations = cfg.get("configurations", [])
    quality_prompts: list[str] = cfg.get("quality_prompts", [])
    out_dir = output_dir or cfg.get("output_dir", "results/raw")

    if not configurations:
        console.print("[red]No configurations defined in config.[/red]")
        raise typer.Exit(1)

    console.print("\n[bold cyan]Experiment: Quantization Comparison[/bold cyan]")
    console.print(f"Configurations: {[c['name'] for c in configurations]}\n")

    summaries: list[BenchmarkSummary] = []
    config_names: list[str] = []
    quality_results: dict[str, list[dict]] = {}

    for exp_cfg in configurations:
        name = exp_cfg.get("name", "unnamed")
        console.rule(f"[bold]Configuration: {name}[/bold]")

        model = exp_cfg.get("model", "facebook/opt-125m")
        quantization = exp_cfg.get("quantization")
        dtype = exp_cfg.get("dtype", "float16")

        server_cfg = ServerConfig.from_dict(exp_cfg)
        proc = None

        try:
            proc = _start_vllm_server(
                server_cfg,
                timeout=cfg.get("server_ready_timeout_sec", 360),
            )

            # Benchmark
            run_cfg = dict(cfg)
            run_cfg.update(
                {
                    "model": model,
                    "dtype": dtype,
                    "quantization": quantization,
                    "experiment_tag": f"{cfg.get('experiment_tag', 'quantization')}_{name}",
                }
            )

            summary, results = asyncio.run(
                run_benchmark_async(
                    config=run_cfg,
                    server_url_override=server_cfg.base_url,
                )
            )
            summaries.append(summary)
            config_names.append(name)

            # Save raw results
            tag = f"{cfg.get('experiment_tag', 'quantization')}_{name}"
            out_path = _make_output_path(out_dir, tag)
            _save_results(out_path, summary, results, env_info, run_cfg)

            # Quality sanity check
            if quality_prompts:
                console.print("\n[cyan]Running quality sanity prompts...[/cyan]")
                q_results = asyncio.run(
                    _run_quality_prompts(
                        base_url=server_cfg.base_url,
                        model=model,
                        prompts=quality_prompts,
                    )
                )
                quality_results[name] = q_results
                for qr in q_results:
                    console.print(f"  Prompt: [dim]{qr['prompt'][:60]}[/dim]")
                    if qr["error"]:
                        console.print(f"  Response: [red]ERROR: {qr['error']}[/red]")
                    else:
                        console.print(f"  Response: [green]{qr['response'][:100]}[/green]")

            console.print(
                f"\n  [green]Done[/green] {name}: "
                f"{format_metric(summary.requests_per_sec, 2)} req/s | "
                f"VRAM peak={format_metric(summary.vram_peak_gb, 2)} GB | "
                f"TTFT={format_metric(summary.ttft_mean_ms)} ms"
            )

        except Exception as e:
            console.print(f"[red]Configuration {name} failed: {e}[/red]")
            logger.exception("Quantization experiment failed for config=%s", name)
        finally:
            if proc is not None:
                _stop_vllm_server(proc)

    if summaries:
        _print_comparison_table(summaries, config_names)
        _save_quality_report(quality_results, out_dir, cfg.get("experiment_tag", "quantization"))
        _save_processed_csv(summaries, out_dir, cfg.get("experiment_tag", "quantization"))


def _print_comparison_table(summaries, names):
    table = Table(title="Quantization Comparison — Summary", header_style="bold magenta")
    for col in [
        "Config",
        "VRAM peak (GB)",
        "Throughput (req/s)",
        "E2E mean (ms)",
        "TTFT mean (ms)",
        "TPOT mean (ms)",
        "Failed",
    ]:
        table.add_column(col, justify="right")

    def _f(v, dec=1):
        return f"{v:.{dec}f}" if v is not None else "N/A"

    for n, s in zip(names, summaries, strict=True):
        table.add_row(
            n,
            _f(s.vram_peak_gb, 2),
            _f(s.requests_per_sec, 2),
            _f(s.e2e_mean_ms),
            _f(s.ttft_mean_ms),
            _f(s.tpot_mean_ms),
            str(s.n_failed),
        )
    console.print(table)


def _save_quality_report(quality_results, out_dir, tag):
    if not quality_results:
        return
    proc_dir = Path(out_dir).parent / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = proc_dir / f"{tag}_quality_{ts}.json"
    with open(out_path, "w") as f:
        json.dump(quality_results, f, indent=2)
    console.print(f"[cyan]Quality report saved: {out_path}[/cyan]")
    console.print(
        "[yellow]NOTE: Quality results require human review. "
        "No automated pass/fail threshold is applied.[/yellow]"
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
