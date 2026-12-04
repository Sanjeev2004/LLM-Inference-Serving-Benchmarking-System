"""
analysis/analyze_results.py
============================
Aggregate raw JSON result files into processed CSV summaries.

This script reads all JSON files in results/raw/, extracts the summary
block from each, and produces consolidated CSV files per experiment type.

Usage:
    python analysis/analyze_results.py
    python analysis/analyze_results.py --input results/raw/ --output results/processed/

Output:
    results/processed/all_summaries.csv        — all experiments combined
    results/processed/concurrency_summary.csv  — concurrency sweep
    results/processed/context_length_summary.csv
    results/processed/precision_summary.csv
    results/processed/quantization_summary.csv
    results/processed/caching_summary.csv

Each row in a CSV corresponds to one benchmark run (one JSON file).
All values come directly from the JSON — nothing is computed here beyond
simple filtering and reshaping.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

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


def _load_json(path: Path) -> dict | None:
    """Load one JSON result file. Returns None on parse error."""
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        logger.warning("Failed to load %s: %s", path, e)
        return None


def _extract_row(data: dict, source_file: str) -> dict:
    """
    Flatten a result JSON into a single row dict.

    Combines metadata.environment + summary fields.
    Config fields are also included for reproducibility.
    """
    summary = data.get("summary", {})
    env = data.get("metadata", {}).get("environment", {})
    cfg = data.get("metadata", {}).get("config", {})

    row = {
        "source_file": source_file,
        # Environment
        "python_version": env.get("python_version", ""),
        "pytorch_version": env.get("pytorch_version", ""),
        "vllm_version": env.get("vllm_version", ""),
        "cuda_version": env.get("cuda_version", ""),
        "gpu_name": env.get("gpu_name", ""),
        "gpu_vram_total_gb": env.get("gpu_vram_total_gb"),
    }

    # All summary fields
    row.update(summary)

    # Key config fields (in case summary is missing some)
    for key in [
        "model",
        "dtype",
        "quantization",
        "concurrency",
        "input_tokens",
        "output_tokens",
        "num_requests",
    ]:
        if key not in row or row[key] is None:
            row[key] = cfg.get(key)

    return row


@app.command()
def main(
    input_dir: Path = typer.Option(
        Path("results/raw"),
        "--input",
        "-i",
        help="Directory containing raw JSON result files.",
    ),
    output_dir: Path = typer.Option(
        Path("results/processed"),
        "--output",
        "-o",
        help="Directory for processed CSV output.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """
    Aggregate raw JSON benchmark results into processed CSV summaries.

    Reads all *.json files in the input directory, groups them by
    experiment_tag, and writes one CSV per experiment type plus a
    combined all_summaries.csv.
    """
    if not input_dir.exists():
        console.print(f"[red]Input directory does not exist: {input_dir}[/red]")
        raise typer.Exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    json_files = sorted(input_dir.glob("*.json"))
    if not json_files:
        console.print(f"[yellow]No JSON files found in {input_dir}[/yellow]")
        raise typer.Exit(0)

    console.print(f"[cyan]Loading {len(json_files)} JSON files from {input_dir}[/cyan]")

    rows: list[dict] = []
    for jf in json_files:
        data = _load_json(jf)
        if data is None:
            continue
        row = _extract_row(data, source_file=jf.name)
        rows.append(row)
        if verbose:
            tag = row.get("experiment_tag", "unknown")
            console.print(f"  [dim]{jf.name}[/dim] → tag={tag}")

    if not rows:
        console.print("[red]No valid result rows extracted.[/red]")
        raise typer.Exit(1)

    df_all = pd.DataFrame(rows)

    # Sort for consistent output
    sort_cols = [
        c for c in ["experiment_tag", "concurrency", "input_tokens", "dtype"] if c in df_all.columns
    ]
    if sort_cols:
        df_all = df_all.sort_values(sort_cols)

    # Write combined CSV
    all_csv = output_dir / "all_summaries.csv"
    df_all.to_csv(all_csv, index=False)
    console.print(f"[green]All summaries: {all_csv} ({len(df_all)} rows)[/green]")

    for out_path in write_grouped_summaries(df_all, output_dir):
        console.print(f"  [cyan]{out_path.stem}:[/cyan] {out_path}")

    # Print a preview table of key metrics
    _print_preview(df_all)


def write_grouped_summaries(df: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Write one CSV per experiment family.

    Tags such as ``quantization_baseline_fp16`` and ``quantization_bnb_int8``
    belong in the same ``quantization_summary.csv``. Grouping by the raw tag
    and writing that shared path inside the loop used to keep only the last group.
    """
    if "experiment_tag" not in df.columns:
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[pd.DataFrame]] = {}
    for tag, group_df in df.groupby("experiment_tag", sort=False):
        base_tag = _normalize_tag(str(tag))
        grouped.setdefault(base_tag, []).append(group_df)

    written: list[Path] = []
    for base_tag, frames in grouped.items():
        out_path = output_dir / f"{base_tag}_summary.csv"
        pd.concat(frames, ignore_index=True).to_csv(out_path, index=False)
        written.append(out_path)
    return written


def load_summary_frame(input_dir: Path) -> pd.DataFrame:
    """Load every result JSON in ``input_dir`` into one dataframe."""
    rows: list[dict] = []
    for path in sorted(input_dir.glob("*.json")):
        data = _load_json(path)
        if data is None:
            continue
        rows.append(_extract_row(data, source_file=path.name))
    return pd.DataFrame(rows)


def _normalize_tag(tag: str) -> str:
    """
    Normalize an experiment tag to its base name for CSV grouping.
    e.g. "concurrency_c4" → "concurrency"
         "precision_float16" → "precision"
    """
    for base in [
        "concurrency",
        "context_length",
        "precision",
        "quantization",
        "caching",
        "baseline",
    ]:
        if tag.startswith(base):
            return base
    return tag.split("_")[0]


def _print_preview(df: pd.DataFrame) -> None:
    """Print a compact summary table of key metrics across all runs."""
    if df.empty:
        return

    key_cols = [
        "experiment_tag",
        "model",
        "dtype",
        "concurrency",
        "input_tokens",
        "requests_per_sec",
        "ttft_mean_ms",
        "e2e_p95_ms",
        "vram_peak_gb",
        "n_failed",
    ]
    available = [c for c in key_cols if c in df.columns]
    preview = df[available].copy()

    # Format floats
    for col in ["requests_per_sec", "ttft_mean_ms", "e2e_p95_ms", "vram_peak_gb"]:
        if col in preview.columns:
            preview[col] = preview[col].apply(lambda x: f"{x:.2f}" if pd.notna(x) else "N/A")

    console.print("\n[bold]Preview of all results:[/bold]")
    from rich.table import Table

    table = Table(header_style="bold")
    for col in available:
        table.add_column(col.replace("_", " "), max_width=18)

    for _, row in preview.iterrows():
        table.add_row(*[str(row.get(c, "N/A")) for c in available])

    from rich.console import Console as RC

    RC().print(table)


if __name__ == "__main__":
    app()
