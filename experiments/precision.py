"""
experiments/precision.py
========================
Experiment 3 — Floating-Point Precision Comparison

Background:
    Modern NVIDIA GPUs perform matrix multiplications in reduced precision
    (FP16 or BF16) using Tensor Cores, which are significantly faster than
    FP32 on the same hardware. The trade-off is reduced numerical range/precision,
    which is acceptable for inference in most LLMs.

    FP16 (IEEE 754 half precision):
      - 1 sign bit, 5 exponent bits, 10 mantissa bits
      - Range: ~6e-5 to 65504
      - 2 bytes per element → 2× VRAM reduction vs FP32
      - Supported: all NVIDIA GPUs with CUDA compute >= 6.0

    BF16 (Brain Float 16, Google):
      - 1 sign bit, 8 exponent bits, 7 mantissa bits
      - Same exponent range as FP32 — more numerically stable for training
      - 2 bytes per element → same VRAM as FP16
      - Supported: Ampere+ (compute capability >= 8.0): A100, A10, RTX 3090/4090

    FP32:
      - 4 bytes per element → 2× more VRAM than FP16/BF16
      - Universally supported, slowest on Tensor Core hardware

Hypothesis:
    FP16/BF16 use ~half the VRAM of FP32 and run faster on tensor-core GPUs.
    BF16 will be skipped automatically on pre-Ampere hardware.

Protocol:
    For each dtype, the vLLM server must be restarted with the new dtype.
    This experiment therefore requires MANAGING the server process.

    ** IMPORTANT FOR RUNNING **:
    This experiment starts and stops the vLLM server for each dtype.
    Ensure no other vLLM server is running on the target port.
    Run with: python experiments/precision.py --config configs/precision.yaml --manage-server

    If --manage-server is NOT set, the experiment assumes a server is running
    with the correct dtype and only runs the benchmark part.

Controlled variables:
    model, max_model_len, gpu_memory_utilization,
    input_tokens, output_tokens, concurrency, num_requests, random_seed

Variable:
    dtype — float32, float16, bfloat16
"""

from __future__ import annotations

import asyncio
import logging
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import typer
import yaml
from rich.console import Console
from rich.table import Table

from benchmark.client import BenchmarkClient
from benchmark.metrics import BenchmarkSummary, format_metric
from benchmark.preflight import resolve_server_url
from benchmark.run_benchmark import _make_output_path, _save_results, run_benchmark_async
from server.server_config import ServerConfig, get_environment_info, supports_bfloat16

app = typer.Typer(add_completion=False)
console = Console()
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def _start_vllm_server(server_cfg: ServerConfig, timeout: float = 300.0) -> subprocess.Popen:
    """
    Start vLLM server as a subprocess and wait for it to become healthy.

    Returns:
        The running subprocess.Popen object.

    Raises:
        RuntimeError if the server does not become healthy within timeout.
    """
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server"] + server_cfg.to_vllm_args()
    console.print(f"[cyan]Starting server: {' '.join(cmd)}[/cyan]")

    # Write logs to a file. Piping stdout and never reading it deadlocks once
    # the pipe buffer fills, which hides the server behind a health-check timeout.
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"vllm_port{server_cfg.port}.log"
    # Kept open for the life of the process and closed in _stop_vllm_server.
    log_file = open(log_path, "w", encoding="utf-8")  # noqa: SIM115
    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    proc._bench_log_file = log_file  # type: ignore[attr-defined]
    proc._bench_log_path = log_path  # type: ignore[attr-defined]

    client = BenchmarkClient(base_url=server_cfg.base_url, model=server_cfg.model)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log_file.flush()
            raise RuntimeError(
                "vLLM server exited unexpectedly. Log tail:\n" + _read_log_tail(log_path)
            )
        time.sleep(3)
        try:
            ready = asyncio.run(client.health_check(server_cfg.base_url, timeout=3.0))
        except Exception:
            ready = False
        if ready:
            console.print(f"[green]Server ready at {server_cfg.base_url}[/green]")
            return proc

    _stop_vllm_server(proc)
    raise RuntimeError(
        f"vLLM server did not become healthy within {timeout}s. Log tail:\n"
        + _read_log_tail(log_path)
    )


def _read_log_tail(path: Path, n: int = 40) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return f"(could not read {path}: {exc})"
    return "\n".join(lines[-n:])


def _stop_vllm_server(proc: subprocess.Popen) -> None:
    """Gracefully stop the vLLM server subprocess and close its log file."""
    if proc.poll() is None:
        console.print("[yellow]Stopping vLLM server...[/yellow]")
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        console.print("[yellow]Server stopped.[/yellow]")
        # Allow GPU memory to fully release
        time.sleep(3)
    log_file = getattr(proc, "_bench_log_file", None)
    if log_file is not None and not log_file.closed:
        log_file.close()


@app.command()
def main(
    config: Path = typer.Option(
        "configs/precision.yaml",
        "--config",
        "-c",
        exists=True,
    ),
    server_url: str | None = typer.Option(
        None,
        "--server-url",
        help="vLLM server base URL when --manage-server is not set.",
    ),
    output_dir: str | None = typer.Option(None, "--output-dir"),
    manage_server: bool = typer.Option(
        False,
        "--manage-server",
        help="Start/stop vLLM server for each dtype. Requires vLLM installed.",
    ),
) -> None:
    """
    Run the precision comparison experiment (FP32 / FP16 / BF16).

    Use --manage-server to automatically restart the vLLM server for each dtype.
    Without --manage-server, the server must already be running with the correct dtype.
    """
    with open(config) as f:
        cfg = yaml.safe_load(f)

    env_info = get_environment_info()
    dtype_levels: list[str] = cfg.get("dtype_levels", ["float32", "float16", "bfloat16"])
    out_dir = output_dir or cfg.get("output_dir", "results/raw")

    # Filter out BF16 if GPU doesn't support it
    bf16_supported = supports_bfloat16()
    if not bf16_supported and "bfloat16" in dtype_levels:
        console.print(
            "[yellow]bfloat16 not supported on this GPU (requires Ampere, compute >= 8.0). "
            "Skipping bfloat16.[/yellow]"
        )
        dtype_levels = [d for d in dtype_levels if d != "bfloat16"]

    if not dtype_levels:
        console.print("[red]No valid dtype levels after capability check.[/red]")
        raise typer.Exit(1)

    console.print("\n[bold cyan]Experiment: Precision Comparison[/bold cyan]")
    console.print(f"Dtypes: {dtype_levels}")
    console.print(f"BF16 supported: {bf16_supported}")
    console.print(f"Manage server: {manage_server}\n")

    summaries: list[BenchmarkSummary] = []
    dtype_names: list[str] = []

    for dtype in dtype_levels:
        console.rule(f"[bold]dtype = {dtype}[/bold]")

        proc: subprocess.Popen | None = None

        run_cfg = dict(cfg)
        run_cfg["dtype"] = dtype

        try:
            if manage_server:
                server_cfg = ServerConfig.from_dict(
                    {
                        "model": cfg.get("model", "facebook/opt-125m"),
                        "dtype": dtype,
                        "max_model_len": cfg.get("max_model_len", 2048),
                        "gpu_memory_utilization": cfg.get("gpu_memory_utilization", 0.85),
                        "port": cfg.get("port", 8000),
                    }
                )
                proc = _start_vllm_server(
                    server_cfg, timeout=cfg.get("server_ready_timeout_sec", 300)
                )
                url = server_cfg.base_url
            else:
                url = resolve_server_url(cfg, server_url)
                console.print(
                    f"[yellow]--manage-server not set. "
                    f"Assuming server at {url} is running with dtype={dtype}.[/yellow]"
                )

            summary, results = asyncio.run(
                run_benchmark_async(
                    config=run_cfg,
                    server_url_override=url,
                )
            )
            summaries.append(summary)
            dtype_names.append(dtype)

            tag = f"{cfg.get('experiment_tag', 'precision')}_{dtype}"
            out_path = _make_output_path(out_dir, tag)
            _save_results(out_path, summary, results, env_info, run_cfg)

            console.print(
                f"  [green]Done[/green] {dtype}: "
                f"{format_metric(summary.requests_per_sec, 2)} req/s | "
                f"VRAM peak={format_metric(summary.vram_peak_gb, 2)} GB"
            )

        except Exception as e:
            console.print(f"[red]dtype={dtype} failed: {e}[/red]")
            logger.exception("Precision experiment failed for dtype=%s", dtype)
        finally:
            if proc is not None:
                _stop_vllm_server(proc)

    if summaries:
        _print_comparison_table(summaries, dtype_names)
        _save_processed_csv(summaries, out_dir, cfg.get("experiment_tag", "precision"))


def _print_comparison_table(summaries: list[BenchmarkSummary], dtypes: list[str]) -> None:
    table = Table(title="Precision Comparison — Summary", header_style="bold magenta")
    for col in [
        "dtype",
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

    for d, s in zip(dtypes, summaries, strict=True):
        table.add_row(
            d,
            _f(s.vram_peak_gb, 2),
            _f(s.requests_per_sec, 2),
            _f(s.e2e_mean_ms),
            _f(s.ttft_mean_ms),
            _f(s.tpot_mean_ms),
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
