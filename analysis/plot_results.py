"""
analysis/plot_results.py
========================
Generate publication-quality plots from processed CSV files.

Design principles:
  - All values come from CSV files (measured data). Nothing is hardcoded.
  - Each plot function is self-contained and gracefully skips if required
    data columns are missing or empty.
  - Plots are saved as PNG (300 DPI) suitable for README embedding.
  - No plot is generated with fabricated data.

Generated plots (when data is available):
  1. concurrency_vs_throughput.png
  2. concurrency_vs_p95_latency.png
  3. concurrency_vs_ttft.png
  4. concurrency_vs_gpu_util.png
  5. concurrency_vs_vram.png
  6. context_length_vs_ttft.png
  7. context_length_vs_vram.png
  8. precision_vs_throughput.png
  9. precision_vs_vram.png
  10. quantization_comparison.png
  11. caching_ttft_comparison.png

Usage:
    python analysis/plot_results.py
    python analysis/plot_results.py --input results/processed/ --output results/plots/
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend — no display required
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from rich.console import Console

app = typer.Typer(add_completion=False)
console = Console()
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
STYLE = {
    "figure.dpi": 150,
    "figure.figsize": (8, 5),
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
}
plt.rcParams.update(STYLE)

COLORS = plt.cm.tab10.colors  # type: ignore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_csv(processed_dir: Path, name: str) -> pd.DataFrame | None:
    """Load a processed CSV file. Returns None if not found or empty."""
    path = processed_dir / name
    if not path.exists():
        logger.info("CSV not found (skipping): %s", path)
        return None
    df = pd.read_csv(path)
    if df.empty:
        logger.info("CSV is empty (skipping): %s", path)
        return None
    return df


def _save_fig(fig: plt.Figure, out_dir: Path, name: str) -> None:
    out_path = out_dir / name
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    console.print(f"  [green]Saved:[/green] {out_path}")


def _col(df: pd.DataFrame, col: str) -> pd.Series | None:
    """Return a column as numeric series, or None if missing/all-NaN."""
    if col not in df.columns:
        return None
    s = pd.to_numeric(df[col], errors="coerce")
    if s.isna().all():
        return None
    return s


# ---------------------------------------------------------------------------
# Concurrency plots
# ---------------------------------------------------------------------------


def plot_concurrency_vs_throughput(df: pd.DataFrame, out_dir: Path) -> bool:
    x = _col(df, "concurrency")
    y = _col(df, "requests_per_sec")
    if x is None or y is None:
        return False

    fig, ax = plt.subplots()
    ax.plot(x, y, "o-", color=COLORS[0], linewidth=2, markersize=7)
    ax.set_xlabel("Concurrency (simultaneous requests)")
    ax.set_ylabel("Throughput (requests / second)")
    ax.set_title("Concurrency vs Throughput")
    ax.set_xticks(sorted(x.unique()))
    fig.tight_layout()
    _save_fig(fig, out_dir, "concurrency_vs_throughput.png")
    return True


def plot_concurrency_vs_latency(df: pd.DataFrame, out_dir: Path) -> bool:
    x = _col(df, "concurrency")
    p50 = _col(df, "e2e_p50_ms")
    p95 = _col(df, "e2e_p95_ms")
    p99 = _col(df, "e2e_p99_ms")
    if x is None or all(s is None for s in [p50, p95, p99]):
        return False

    fig, ax = plt.subplots()
    xticks = sorted(x.unique())
    for label, series, color in [
        ("p50", p50, COLORS[0]),
        ("p95", p95, COLORS[1]),
        ("p99", p99, COLORS[2]),
    ]:
        if series is not None:
            ax.plot(x, series, "o-", color=color, label=label, linewidth=2, markersize=7)

    ax.set_xlabel("Concurrency (simultaneous requests)")
    ax.set_ylabel("E2E Latency (ms)")
    ax.set_title("Concurrency vs E2E Latency (p50/p95/p99)")
    ax.set_xticks(xticks)
    ax.legend()
    fig.tight_layout()
    _save_fig(fig, out_dir, "concurrency_vs_p95_latency.png")
    return True


def plot_concurrency_vs_ttft(df: pd.DataFrame, out_dir: Path) -> bool:
    x = _col(df, "concurrency")
    p50 = _col(df, "ttft_p50_ms")
    p95 = _col(df, "ttft_p95_ms")
    if x is None or (p50 is None and p95 is None):
        return False

    fig, ax = plt.subplots()
    xticks = sorted(x.unique())
    for label, series, color in [("TTFT p50", p50, COLORS[0]), ("TTFT p95", p95, COLORS[1])]:
        if series is not None:
            ax.plot(x, series, "o-", color=color, label=label, linewidth=2, markersize=7)

    ax.set_xlabel("Concurrency (simultaneous requests)")
    ax.set_ylabel("TTFT (ms)")
    ax.set_title("Concurrency vs Time to First Token")
    ax.set_xticks(xticks)
    ax.legend()
    fig.tight_layout()
    _save_fig(fig, out_dir, "concurrency_vs_ttft.png")
    return True


def plot_concurrency_vs_gpu_util(df: pd.DataFrame, out_dir: Path) -> bool:
    x = _col(df, "concurrency")
    y_mean = _col(df, "gpu_util_mean_pct")
    y_max = _col(df, "gpu_util_max_pct")
    if x is None or (y_mean is None and y_max is None):
        return False

    fig, ax = plt.subplots()
    xticks = sorted(x.unique())
    for label, series, color in [
        ("mean util %", y_mean, COLORS[0]),
        ("max util %", y_max, COLORS[1]),
    ]:
        if series is not None:
            ax.plot(x, series, "o-", color=color, label=label, linewidth=2, markersize=7)

    ax.set_xlabel("Concurrency (simultaneous requests)")
    ax.set_ylabel("GPU Utilization (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Concurrency vs GPU Utilization")
    ax.set_xticks(xticks)
    ax.legend()
    fig.tight_layout()
    _save_fig(fig, out_dir, "concurrency_vs_gpu_util.png")
    return True


def plot_concurrency_vs_vram(df: pd.DataFrame, out_dir: Path) -> bool:
    x = _col(df, "concurrency")
    y = _col(df, "vram_peak_gb")
    if x is None or y is None:
        return False

    fig, ax = plt.subplots()
    ax.plot(x, y, "o-", color=COLORS[3], linewidth=2, markersize=7)
    ax.set_xlabel("Concurrency (simultaneous requests)")
    ax.set_ylabel("Peak VRAM (GB)")
    ax.set_title("Concurrency vs Peak VRAM Usage")
    ax.set_xticks(sorted(x.unique()))
    fig.tight_layout()
    _save_fig(fig, out_dir, "concurrency_vs_vram.png")
    return True


# ---------------------------------------------------------------------------
# Context length plots
# ---------------------------------------------------------------------------


def plot_context_length_vs_ttft(df: pd.DataFrame, out_dir: Path) -> bool:
    x = _col(df, "input_tokens")
    mean = _col(df, "ttft_mean_ms")
    p95 = _col(df, "ttft_p95_ms")
    if x is None or (mean is None and p95 is None):
        return False

    df_s = df.assign(_x=x).sort_values("_x")
    x_sorted = pd.to_numeric(df_s["input_tokens"], errors="coerce")

    fig, ax = plt.subplots()
    for label, col_name, color in [
        ("TTFT mean", "ttft_mean_ms", COLORS[0]),
        ("TTFT p95", "ttft_p95_ms", COLORS[1]),
    ]:
        s = _col(df_s, col_name)
        if s is not None:
            ax.plot(x_sorted, s.values, "o-", color=color, label=label, linewidth=2, markersize=7)

    ax.set_xlabel("Input Tokens (prompt length)")
    ax.set_ylabel("TTFT (ms)")
    ax.set_title(
        "Context Length vs Time to First Token\n"
        "(Expected: grows with input length due to prefill cost)"
    )
    ax.legend()
    fig.tight_layout()
    _save_fig(fig, out_dir, "context_length_vs_ttft.png")
    return True


def plot_context_length_vs_vram(df: pd.DataFrame, out_dir: Path) -> bool:
    x = _col(df, "input_tokens")
    y = _col(df, "vram_peak_gb")
    if x is None or y is None:
        return False

    df_s = df.sort_values("input_tokens")
    x_s = pd.to_numeric(df_s["input_tokens"], errors="coerce")
    y_s = pd.to_numeric(df_s["vram_peak_gb"], errors="coerce")

    fig, ax = plt.subplots()
    ax.plot(x_s, y_s, "s-", color=COLORS[3], linewidth=2, markersize=7)
    ax.set_xlabel("Input Tokens (prompt length)")
    ax.set_ylabel("Peak VRAM (GB)")
    ax.set_title("Context Length vs Peak VRAM\n(KV cache grows with sequence length)")
    fig.tight_layout()
    _save_fig(fig, out_dir, "context_length_vs_vram.png")
    return True


# ---------------------------------------------------------------------------
# Precision plots
# ---------------------------------------------------------------------------


def plot_precision_vs_throughput(df: pd.DataFrame, out_dir: Path) -> bool:
    if "dtype" not in df.columns:
        return False
    dtypes = df["dtype"].tolist()
    y = _col(df, "requests_per_sec")
    if y is None:
        return False

    fig, ax = plt.subplots()
    bars = ax.bar(dtypes, y.values, color=COLORS[: len(dtypes)], edgecolor="black", linewidth=0.5)
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set_xlabel("Dtype")
    ax.set_ylabel("Throughput (requests / second)")
    ax.set_title("Precision vs Throughput")
    fig.tight_layout()
    _save_fig(fig, out_dir, "precision_vs_throughput.png")
    return True


def plot_precision_vs_vram(df: pd.DataFrame, out_dir: Path) -> bool:
    if "dtype" not in df.columns:
        return False
    dtypes = df["dtype"].tolist()
    y = _col(df, "vram_peak_gb")
    if y is None:
        return False

    fig, ax = plt.subplots()
    bars = ax.bar(dtypes, y.values, color=COLORS[: len(dtypes)], edgecolor="black", linewidth=0.5)
    ax.bar_label(bars, fmt="%.2f GB", padding=3)
    ax.set_xlabel("Dtype")
    ax.set_ylabel("Peak VRAM (GB)")
    ax.set_title("Precision vs Peak VRAM Usage")
    fig.tight_layout()
    _save_fig(fig, out_dir, "precision_vs_vram.png")
    return True


# ---------------------------------------------------------------------------
# Quantization comparison plot
# ---------------------------------------------------------------------------


def plot_quantization_comparison(df: pd.DataFrame, out_dir: Path) -> bool:
    metrics = {
        "VRAM peak (GB)": "vram_peak_gb",
        "Throughput (req/s)": "requests_per_sec",
        "E2E mean (ms)": "e2e_mean_ms",
        "TTFT mean (ms)": "ttft_mean_ms",
    }

    # Use experiment_tag or quantization as config label
    if "experiment_tag" in df.columns:
        labels = df["experiment_tag"].tolist()
    elif "quantization" in df.columns:
        labels = df["quantization"].fillna("fp16_baseline").tolist()
    else:
        labels = [f"Config {i}" for i in range(len(df))]

    available = {k: _col(df, v) for k, v in metrics.items() if _col(df, v) is not None}
    if not available:
        return False

    n_metrics = len(available)
    fig, axes = plt.subplots(1, n_metrics, figsize=(4 * n_metrics, 5))
    if n_metrics == 1:
        axes = [axes]

    for ax, (metric_label, series) in zip(axes, available.items(), strict=True):
        bars = ax.bar(
            labels, series.values, color=COLORS[: len(labels)], edgecolor="black", linewidth=0.5
        )
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=9)
        ax.set_title(metric_label, fontsize=11)
        ax.set_ylabel(metric_label)
        ax.tick_params(axis="x", rotation=20)

    fig.suptitle("Quantization Comparison", fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, out_dir, "quantization_comparison.png")
    return True


# ---------------------------------------------------------------------------
# Caching comparison plot
# ---------------------------------------------------------------------------


def plot_caching_ttft_comparison(df: pd.DataFrame, out_dir: Path) -> bool:
    metrics = ["ttft_p50_ms", "ttft_p95_ms", "ttft_p99_ms"]
    labels = df.get("experiment_tag", pd.Series(["No caching", "With caching"])).tolist()

    available = [m for m in metrics if _col(df, m) is not None]
    if not available:
        return False

    x = np.arange(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9, 5))

    for i, metric in enumerate(available):
        s = _col(df, metric)
        bars = ax.bar(
            x + i * width,
            s.values,
            width,
            label=metric.replace("_", " ").upper(),
            color=COLORS[i],
            edgecolor="black",
            linewidth=0.5,
        )
        ax.bar_label(bars, fmt="%.0f ms", padding=2, fontsize=9)

    ax.set_xlabel("Configuration")
    ax.set_ylabel("TTFT (ms)")
    ax.set_title("Prefix Caching vs TTFT\n(Lower is better — cache hits skip prefill)")
    ax.set_xticks(x + width)
    ax.set_xticklabels(labels)
    ax.legend()
    fig.tight_layout()
    _save_fig(fig, out_dir, "caching_ttft_comparison.png")
    return True


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


@app.command()
def main(
    input_dir: Path = typer.Option(
        Path("results/processed"),
        "--input",
        "-i",
        help="Directory containing processed CSV files.",
    ),
    output_dir: Path = typer.Option(
        Path("results/plots"),
        "--output",
        "-o",
        help="Directory for output PNG plots.",
    ),
) -> None:
    """
    Generate matplotlib figures from processed benchmark CSV files.

    All values are read from measured data. Nothing is hardcoded.
    Plots are skipped gracefully if required columns are missing.
    """
    if not input_dir.exists():
        console.print(f"[red]Input directory does not exist: {input_dir}[/red]")
        raise typer.Exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    generated = 0

    # --- Concurrency ---
    df_conc = _load_csv(input_dir, "concurrency_summary.csv")
    if df_conc is not None:
        console.print("[bold]Concurrency plots:[/bold]")
        generated += plot_concurrency_vs_throughput(df_conc, output_dir)
        generated += plot_concurrency_vs_latency(df_conc, output_dir)
        generated += plot_concurrency_vs_ttft(df_conc, output_dir)
        generated += plot_concurrency_vs_gpu_util(df_conc, output_dir)
        generated += plot_concurrency_vs_vram(df_conc, output_dir)

    # --- Context length ---
    df_ctx = _load_csv(input_dir, "context_length_summary.csv")
    if df_ctx is not None:
        console.print("[bold]Context length plots:[/bold]")
        generated += plot_context_length_vs_ttft(df_ctx, output_dir)
        generated += plot_context_length_vs_vram(df_ctx, output_dir)

    # --- Precision ---
    df_prec = _load_csv(input_dir, "precision_summary.csv")
    if df_prec is not None:
        console.print("[bold]Precision plots:[/bold]")
        generated += plot_precision_vs_throughput(df_prec, output_dir)
        generated += plot_precision_vs_vram(df_prec, output_dir)

    # --- Quantization ---
    df_quant = _load_csv(input_dir, "quantization_summary.csv")
    if df_quant is not None:
        console.print("[bold]Quantization plots:[/bold]")
        generated += plot_quantization_comparison(df_quant, output_dir)

    # --- Caching ---
    df_cache = _load_csv(input_dir, "caching_summary.csv")
    if df_cache is not None:
        console.print("[bold]Caching plots:[/bold]")
        generated += plot_caching_ttft_comparison(df_cache, output_dir)

    console.print(f"\n[bold green]Generated {generated} plots → {output_dir}[/bold green]")

    if generated == 0:
        console.print(
            "[yellow]No plots generated. Run experiments first, then:\n"
            "  python analysis/analyze_results.py\n"
            "  python analysis/plot_results.py[/yellow]"
        )


if __name__ == "__main__":
    app()
