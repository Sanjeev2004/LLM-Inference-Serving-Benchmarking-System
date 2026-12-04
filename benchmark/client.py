"""
benchmark/client.py
===================
Asynchronous HTTP client for the vLLM OpenAI-compatible API.

Design
------
- Uses httpx.AsyncClient for HTTP/1.1 and HTTP/2 support.
- Each request is sent with stream=True to capture token-by-token timing.
- Concurrency is controlled via asyncio.Semaphore — NOT via asyncio.gather alone,
  which would otherwise fire all requests simultaneously regardless of concurrency setting.
- TTFT is recorded on the first non-empty SSE data chunk.
- Output tokens are counted from streamed chunks (server-sent events).

Streaming protocol
------------------
vLLM's /v1/completions endpoint returns SSE (Server-Sent Events) when stream=True:

    data: {"id":"...","choices":[{"text":"hello","finish_reason":null}],...}
    data: {"id":"...","choices":[{"text":" world","finish_reason":"stop"}],...}
    data: [DONE]

Each non-[DONE] chunk contributes text tokens to the output.
The token count is approximated from the number of non-empty chunks
(1 token per chunk is typical for vLLM streaming, but not guaranteed).

The request asks for `stream_options.include_usage`. When the server sends
a `usage` object, prompt and completion token counts come from that object.
Chunk counting is only a fallback, and it can disagree with the tokenizer
when a chunk contains more or less than one token.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time

import httpx

from benchmark.metrics import RequestResult
from benchmark.workload import BenchmarkRequest

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# SSE parsing
# ---------------------------------------------------------------------------


def _parse_sse_line(line: str) -> dict | None:
    """
    Parse one SSE line into a dict.

    Returns:
        Parsed JSON dict if the line is a data line and not [DONE].
        None otherwise.
    """
    if not line.startswith("data: "):
        return None
    payload = line[len("data: ") :].strip()
    if payload == "[DONE]":
        return None
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        logger.debug("Could not parse SSE payload: %r", payload)
        return None


# ---------------------------------------------------------------------------
# Single request
# ---------------------------------------------------------------------------


async def _send_request(
    client: httpx.AsyncClient,
    url: str,
    request: BenchmarkRequest,
    timeout: float,
    model: str,
    temperature: float,
) -> RequestResult:
    """
    Send one streaming completion request and record timing data.

    Args:
        client:       Shared httpx.AsyncClient.
        url:          Full URL to /v1/completions.
        request:      BenchmarkRequest with prompt and metadata.
        timeout:      Per-request timeout in seconds.
        model:        Model id the server is serving. vLLM rejects a null model.
        temperature:  Sampling temperature. 0 is greedy and keeps runs comparable.

    Returns:
        RequestResult with timing, token counts, and status.
    """
    result = RequestResult(
        request_id=request.request_id,
        n_prompt_tokens=request.approx_input_tokens,
    )

    payload = {
        "model": model,
        "prompt": request.prompt,
        "max_tokens": request.max_tokens,
        "stream": True,
        "temperature": temperature,
        "stream_options": {"include_usage": True},
    }

    result.t_start = time.monotonic()
    chunk_count = 0
    saw_usage = False

    try:
        async with client.stream(
            "POST",
            url,
            json=payload,
            timeout=timeout,
        ) as response:
            result.http_status = response.status_code

            if response.status_code != 200:
                error_body = await response.aread()
                if isinstance(error_body, (bytes, bytearray)):
                    error_text = error_body.decode("utf-8", errors="replace")
                else:
                    error_text = str(error_body)
                result.error_message = f"HTTP {response.status_code}: {error_text[:200]}"
                result.t_end = time.monotonic()
                return result

            # Process SSE stream
            async for line in response.aiter_lines():
                line = line.strip()
                if not line:
                    continue

                chunk = _parse_sse_line(line)
                if chunk is None:
                    # Either [DONE] or non-data line
                    continue

                # A usage-only chunk often has an empty choices list. Read it
                # before skipping that chunk, or the server token counts are lost.
                usage = chunk.get("usage")
                if isinstance(usage, dict):
                    saw_usage = True
                    if usage.get("prompt_tokens") is not None:
                        result.n_prompt_tokens = int(usage["prompt_tokens"])
                    if usage.get("completion_tokens") is not None:
                        result.n_output_tokens = int(usage["completion_tokens"])

                choices = chunk.get("choices") or []
                if not choices:
                    continue

                text = choices[0].get("text", "")

                # Record first token time
                if result.t_first_token is None and text:
                    result.t_first_token = time.monotonic()

                if text:
                    chunk_count += 1

            result.t_end = time.monotonic()

            # Fall back to chunk count only when the server sent no usage block.
            if not saw_usage:
                result.n_output_tokens = chunk_count

            result.success = True

    except httpx.TimeoutException:
        result.t_end = time.monotonic()
        result.timed_out = True
        result.error_message = f"Timeout after {timeout}s"
        logger.warning("Request %s timed out after %.1fs", request.request_id, timeout)

    except httpx.ConnectError as e:
        result.t_end = time.monotonic()
        result.error_message = f"Connection error: {e}"
        logger.error("Request %s connection error: %s", request.request_id, e)

    except Exception as e:
        result.t_end = time.monotonic()
        result.error_message = f"Unexpected error: {type(e).__name__}: {e}"
        logger.error("Request %s unexpected error: %s", request.request_id, e, exc_info=True)

    return result


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------


class BenchmarkClient:
    """
    Async benchmark client that sends concurrent requests to a vLLM server.

    Concurrency is enforced via asyncio.Semaphore — at most `concurrency`
    requests are in-flight simultaneously. This accurately models real-world
    concurrent load without unbounded task spawning.

    Usage:
        client = BenchmarkClient(
            base_url="http://localhost:8000",
            concurrency=8,
            timeout=120.0,
        )
        results, wall_time = await client.run(requests)
    """

    def __init__(
        self,
        base_url: str,
        concurrency: int = 1,
        timeout: float = 120.0,
        model: str = "facebook/opt-125m",
        temperature: float = 0.0,
    ) -> None:
        self.completions_url = f"{base_url.rstrip('/')}/v1/completions"
        self.concurrency = concurrency
        self.timeout = timeout
        self.model = model
        self.temperature = temperature
        self._semaphore = asyncio.Semaphore(concurrency)

    async def _send_with_semaphore(
        self,
        client: httpx.AsyncClient,
        request: BenchmarkRequest,
        progress_callback=None,
    ) -> RequestResult:
        """Acquire semaphore, send request, release."""
        async with self._semaphore:
            result = await _send_request(
                client=client,
                url=self.completions_url,
                request=request,
                timeout=self.timeout,
                model=self.model,
                temperature=self.temperature,
            )
            if progress_callback:
                progress_callback(result)
            return result

    async def run(
        self,
        requests: list[BenchmarkRequest],
        progress_callback=None,
    ) -> tuple[list[RequestResult], float]:
        """
        Send all requests with controlled concurrency.

        Args:
            requests:           List of BenchmarkRequest to send.
            progress_callback:  Optional callable(RequestResult) called after each request.

        Returns:
            Tuple of (results list, total wall-clock seconds).

        Note:
            Wall time is measured from the first request send to the last
            response received — it is the denominator for throughput calculations.
        """
        limits = httpx.Limits(
            max_connections=self.concurrency + 4,
            max_keepalive_connections=self.concurrency,
        )
        transport = httpx.AsyncHTTPTransport(retries=0)

        async with httpx.AsyncClient(
            limits=limits,
            transport=transport,
            http2=False,  # vLLM uses HTTP/1.1 by default
        ) as http_client:
            wall_start = time.monotonic()

            tasks = [
                self._send_with_semaphore(http_client, req, progress_callback) for req in requests
            ]
            results = await asyncio.gather(*tasks)

            wall_end = time.monotonic()

        return list(results), wall_end - wall_start

    async def health_check(self, base_url: str, timeout: float = 5.0) -> bool:
        """
        Check if the vLLM server health endpoint returns HTTP 200.

        Args:
            base_url: Server base URL.
            timeout:  Request timeout.

        Returns:
            True if server is healthy, False otherwise.
        """
        url = f"{base_url.rstrip('/')}/health"
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(url, timeout=timeout)
                return response.status_code == 200
        except Exception:
            return False

    async def wait_for_server(
        self,
        base_url: str,
        timeout_sec: float = 300.0,
        poll_interval: float = 2.0,
    ) -> bool:
        """
        Poll the health endpoint until the server is ready or timeout expires.

        Args:
            base_url:      Server base URL.
            timeout_sec:   Maximum seconds to wait.
            poll_interval: Seconds between health checks.

        Returns:
            True if server became healthy within timeout.
        """
        deadline = time.monotonic() + timeout_sec
        attempt = 0

        while time.monotonic() < deadline:
            attempt += 1
            if await self.health_check(base_url, timeout=poll_interval):
                logger.info("Server ready after %d health checks", attempt)
                return True
            remaining = deadline - time.monotonic()
            logger.debug(
                "Server not ready (attempt %d), %.0fs remaining...",
                attempt,
                remaining,
            )
            await asyncio.sleep(poll_interval)

        logger.error("Server did not become healthy within %.0fs", timeout_sec)
        return False
