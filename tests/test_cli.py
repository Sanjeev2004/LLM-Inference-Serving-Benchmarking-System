"""The documented CLI entry points run without a server."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_dry_run_baseline_exits_zero():
    result = _run("benchmark/run_benchmark.py", "--config", "configs/baseline.yaml", "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "not a measurement" in result.stdout.lower()


def test_dry_run_rejects_a_prompt_that_does_not_fit(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(
        "\n".join(
            [
                "model: facebook/opt-125m",
                "dtype: float16",
                "max_model_len: 256",
                "input_tokens: 200",
                "output_tokens: 128",
            ]
        )
    )
    result = _run("benchmark/run_benchmark.py", "--config", str(path), "--dry-run")
    assert result.returncode == 1
    assert "max_model_len" in result.stdout
