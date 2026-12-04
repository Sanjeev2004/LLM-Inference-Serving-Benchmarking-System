"""Tests for config preflight. No server and no GPU."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from benchmark.preflight import preflight

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")))
def test_shipped_configs_pass_preflight(path: Path):
    config = yaml.safe_load(path.read_text())
    report = preflight(config)
    assert report.ok, report.errors


def test_baseline_estimate_uses_published_opt_125m_shape():
    config = yaml.safe_load((CONFIGS / "baseline.yaml").read_text())
    report = preflight(config)
    text = report.render()
    assert "not a measurement" in text
    # 125e6 params * 2 bytes. Nameplate size, not a counted checkpoint.
    assert "250000000" in text
    # 2 * 12 * 12 * 64 * 2
    assert "36864" in text


def test_overlong_prompt_is_an_error():
    report = preflight(
        {
            "model": "facebook/opt-125m",
            "dtype": "float16",
            "max_model_len": 256,
            "input_tokens": 200,
            "output_tokens": 128,
        }
    )
    assert not report.ok
    assert any("max_model_len" in error for error in report.errors)


def test_unknown_dtype_is_an_error():
    report = preflight({"model": "facebook/opt-125m", "dtype": "float128"})
    assert not report.ok


def test_request_rate_is_warned_not_applied():
    report = preflight(
        {
            "model": "facebook/opt-125m",
            "dtype": "float16",
            "request_rate": 3.5,
        }
    )
    assert report.ok
    assert any("request_rate" in warning for warning in report.warnings)


def test_env_model_mismatch_is_a_warning(monkeypatch):
    monkeypatch.setenv("MODEL", "some/other-model")
    report = preflight({"model": "facebook/opt-125m", "dtype": "float16"})
    assert report.ok
    assert any("MODEL" in warning for warning in report.warnings)


def test_server_url_env_override(monkeypatch):
    monkeypatch.setenv("SERVER_URL", "http://example.test:9000")
    report = preflight({"model": "facebook/opt-125m", "port": 8000})
    assert "http://example.test:9000" in report.render()
