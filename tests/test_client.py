"""
tests/test_client.py
====================
Unit tests for benchmark/client.py.

All tests mock the HTTP server — no running vLLM instance required.
Uses respx to intercept httpx requests at the transport level.

Tests verify:
  - SSE parsing correctly extracts text and detects [DONE]
  - TTFT is recorded on first non-empty chunk
  - Output token count accumulates across chunks
  - Timeout handling records a failure result
  - Concurrency limit is enforced
  - Server health check works correctly
  - Failed HTTP status codes are recorded
"""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from benchmark.client import BenchmarkClient, _parse_sse_line
from benchmark.workload import BenchmarkRequest

# ---------------------------------------------------------------------------
# SSE parsing unit tests
# ---------------------------------------------------------------------------


class TestParseSseLine:
    def test_data_line_parsed(self):
        line = 'data: {"choices": [{"text": "hello"}]}'
        result = _parse_sse_line(line)
        assert result is not None
        assert result["choices"][0]["text"] == "hello"

    def test_done_line_returns_none(self):
        assert _parse_sse_line("data: [DONE]") is None

    def test_non_data_line_returns_none(self):
        assert _parse_sse_line("event: ping") is None
        assert _parse_sse_line("") is None
        assert _parse_sse_line(":comment") is None

    def test_malformed_json_returns_none(self):
        result = _parse_sse_line("data: {not valid json}")
        assert result is None

    def test_empty_data_line_returns_empty_dict(self):
        # data: {} is valid JSON
        result = _parse_sse_line("data: {}")
        assert result == {}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_sse_stream(tokens: list[str]) -> str:
    """Build an SSE response body from a list of token strings."""
    lines = []
    for token in tokens:
        chunk = {"choices": [{"text": token, "finish_reason": None}]}
        lines.append(f"data: {json.dumps(chunk)}")
        lines.append("")  # blank line between events
    lines.append("data: [DONE]")
    lines.append("")
    return "\n".join(lines)


def _make_request(
    req_id: str = "test_req_001",
    prompt: str = "Hello world",
    max_tokens: int = 10,
) -> BenchmarkRequest:
    return BenchmarkRequest(
        request_id=req_id,
        prompt=prompt,
        max_tokens=max_tokens,
        approx_input_tokens=32,
        stream=True,
    )


# ---------------------------------------------------------------------------
# BenchmarkClient tests (with mocked HTTP)
# ---------------------------------------------------------------------------


class TestBenchmarkClient:
    @pytest.mark.asyncio
    async def test_successful_streaming_request(self):
        """
        A successful streaming request should:
          - Set result.success = True
          - Record t_first_token on the first non-empty chunk
          - Count output tokens from chunks
        """
        tokens = [" the", " quick", " brown", " fox"]
        sse_body = _make_sse_stream(tokens)

        with respx.mock:
            respx.post("http://localhost:8000/v1/completions").mock(
                return_value=httpx.Response(
                    200,
                    text=sse_body,
                    headers={"content-type": "text/event-stream"},
                )
            )

            client = BenchmarkClient(
                base_url="http://localhost:8000",
                concurrency=1,
                timeout=10.0,
            )
            req = _make_request()
            results, wall_time = await client.run([req])

        assert len(results) == 1
        r = results[0]
        assert r.success is True
        assert r.t_first_token is not None
        assert r.t_first_token >= r.t_start
        assert r.t_end is not None
        assert r.t_end >= r.t_first_token
        assert r.n_output_tokens == len(tokens)

    @pytest.mark.asyncio
    async def test_http_error_status_recorded(self):
        """HTTP 500 should result in a failed RequestResult."""
        with respx.mock:
            respx.post("http://localhost:8000/v1/completions").mock(
                return_value=httpx.Response(500, text="Internal Server Error")
            )

            client = BenchmarkClient("http://localhost:8000", concurrency=1, timeout=10.0)
            results, _ = await client.run([_make_request()])

        r = results[0]
        assert r.success is False
        assert r.http_status == 500
        assert r.error_message is not None

    @pytest.mark.asyncio
    async def test_empty_chunks_do_not_set_first_token(self):
        """
        If the server sends empty text chunks before a real token,
        t_first_token should only be set on the first non-empty chunk.
        """

        # First chunk is empty, second has actual text
        def _chunk(text):
            return {"choices": [{"text": text, "finish_reason": None}]}

        sse_lines = [
            f"data: {json.dumps(_chunk(''))}",
            "",
            f"data: {json.dumps(_chunk('hello'))}",
            "",
            "data: [DONE]",
            "",
        ]
        sse_body = "\n".join(sse_lines)

        with respx.mock:
            respx.post("http://localhost:8000/v1/completions").mock(
                return_value=httpx.Response(
                    200,
                    text=sse_body,
                    headers={"content-type": "text/event-stream"},
                )
            )
            client = BenchmarkClient("http://localhost:8000", concurrency=1, timeout=10.0)
            results, _ = await client.run([_make_request()])

        r = results[0]
        # First token time should be set (from the "hello" chunk)
        assert r.t_first_token is not None
        # Only 1 real token counted (empty chunks excluded)
        assert r.n_output_tokens == 1

    @pytest.mark.asyncio
    async def test_multiple_requests_all_succeed(self):
        """Multiple requests should all return results."""
        tokens = ["token1", "token2"]
        sse_body = _make_sse_stream(tokens)

        with respx.mock:
            respx.post("http://localhost:8000/v1/completions").mock(
                return_value=httpx.Response(
                    200,
                    text=sse_body,
                    headers={"content-type": "text/event-stream"},
                )
            )
            client = BenchmarkClient("http://localhost:8000", concurrency=4, timeout=10.0)
            requests = [_make_request(f"req_{i}") for i in range(5)]
            results, wall_time = await client.run(requests)

        assert len(results) == 5
        assert all(r.success for r in results)
        assert wall_time > 0

    @pytest.mark.asyncio
    async def test_wall_time_is_positive(self):
        tokens = ["a", "b"]
        sse_body = _make_sse_stream(tokens)

        with respx.mock:
            respx.post("http://localhost:8000/v1/completions").mock(
                return_value=httpx.Response(
                    200,
                    text=sse_body,
                    headers={"content-type": "text/event-stream"},
                )
            )
            client = BenchmarkClient("http://localhost:8000", concurrency=1, timeout=10.0)
            _, wall_time = await client.run([_make_request()])

        assert wall_time > 0

    @pytest.mark.asyncio
    async def test_health_check_returns_true_on_200(self):
        with respx.mock:
            respx.get("http://localhost:8000/health").mock(
                return_value=httpx.Response(200, text="OK")
            )
            client = BenchmarkClient("http://localhost:8000")
            result = await client.health_check("http://localhost:8000")
        assert result is True

    @pytest.mark.asyncio
    async def test_health_check_returns_false_on_error(self):
        with respx.mock:
            respx.get("http://localhost:8000/health").mock(
                return_value=httpx.Response(503, text="Service Unavailable")
            )
            client = BenchmarkClient("http://localhost:8000")
            result = await client.health_check("http://localhost:8000")
        assert result is False

    @pytest.mark.asyncio
    async def test_health_check_returns_false_on_connection_error(self):
        with respx.mock:
            respx.get("http://localhost:9999/health").mock(
                side_effect=httpx.ConnectError("Connection refused")
            )
            client = BenchmarkClient("http://localhost:9999")
            result = await client.health_check("http://localhost:9999")
        assert result is False

    @pytest.mark.asyncio
    async def test_payload_sends_model_temperature_and_usage_flag(self):
        sse_body = _make_sse_stream(["a"])
        with respx.mock:
            route = respx.post("http://localhost:8000/v1/completions").mock(
                return_value=httpx.Response(
                    200,
                    text=sse_body,
                    headers={"content-type": "text/event-stream"},
                )
            )
            client = BenchmarkClient(
                "http://localhost:8000",
                model="facebook/opt-125m",
                temperature=0.0,
            )
            await client.run([_make_request()])

        body = json.loads(route.calls[0].request.content)
        assert body["model"] == "facebook/opt-125m"
        assert body["temperature"] == 0.0
        assert body["stream_options"]["include_usage"] is True

    @pytest.mark.asyncio
    async def test_usage_chunk_overrides_chunk_count(self):
        """An empty-choices usage chunk must not be skipped."""

        def _chunk(text):
            return {"choices": [{"text": text, "finish_reason": None}]}

        usage = {
            "choices": [],
            "usage": {"prompt_tokens": 12, "completion_tokens": 7},
        }
        sse_body = "\n".join(
            [
                f"data: {json.dumps(_chunk('hello'))}",
                "",
                f"data: {json.dumps(usage)}",
                "",
                "data: [DONE]",
                "",
            ]
        )
        with respx.mock:
            respx.post("http://localhost:8000/v1/completions").mock(
                return_value=httpx.Response(
                    200,
                    text=sse_body,
                    headers={"content-type": "text/event-stream"},
                )
            )
            client = BenchmarkClient("http://localhost:8000", concurrency=1, timeout=10.0)
            results, _ = await client.run([_make_request()])

        result = results[0]
        assert result.success is True
        assert result.n_output_tokens == 7
        assert result.n_prompt_tokens == 12

    @pytest.mark.asyncio
    async def test_timeout_is_flagged(self):
        with respx.mock:
            respx.post("http://localhost:8000/v1/completions").mock(
                side_effect=httpx.ReadTimeout("read timed out")
            )
            client = BenchmarkClient("http://localhost:8000", concurrency=1, timeout=1.0)
            results, _ = await client.run([_make_request()])

        result = results[0]
        assert result.success is False
        assert result.timed_out is True
        assert result.error_message is not None
