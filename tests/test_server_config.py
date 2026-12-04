"""Server config validation. Does not start vLLM."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from server.server_config import ServerConfig


def test_vllm_args_include_model_and_dtype():
    cfg = ServerConfig(model="facebook/opt-125m", dtype="float16", port=8000)
    args = cfg.to_vllm_args()
    assert args[args.index("--model") + 1] == "facebook/opt-125m"
    assert args[args.index("--dtype") + 1] == "float16"
    assert "--enable-prefix-caching" not in args


def test_unknown_dtype_rejected():
    with pytest.raises(ValidationError):
        ServerConfig(dtype="float128")


def test_prefix_caching_flag_requires_a_new_enough_vllm(monkeypatch):
    monkeypatch.setattr("server.server_config._get_vllm_version", lambda: (0, 5, 4))
    cfg = ServerConfig(enable_prefix_caching=True)
    assert "--enable-prefix-caching" in cfg.to_vllm_args()


def test_prefix_caching_flag_skipped_when_vllm_is_missing(monkeypatch):
    monkeypatch.setattr("server.server_config._get_vllm_version", lambda: None)
    cfg = ServerConfig(enable_prefix_caching=True)
    with pytest.warns(RuntimeWarning):
        args = cfg.to_vllm_args()
    assert "--enable-prefix-caching" not in args


def test_from_dict_ignores_benchmark_keys():
    cfg = ServerConfig.from_dict(
        {
            "model": "facebook/opt-125m",
            "dtype": "float16",
            "num_requests": 10,
            "experiment_tag": "baseline",
        }
    )
    assert cfg.model == "facebook/opt-125m"
    assert cfg.dtype == "float16"
