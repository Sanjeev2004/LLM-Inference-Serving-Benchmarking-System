# Interview Notes — LLM Inference & Serving Benchmarking System

Technical Q&A for ML Systems / AI Engineer interviews.

All answers are written to be defensible, accurate, and grounded in this project.
No answers describe experiments that were not implemented or run.

---

## 1. What problem does this project solve?

**Short answer**: It measures how an LLM inference server performs under realistic load — something
you cannot determine by reading a model card or running a single sequential request.

**Detailed**: In production, an LLM inference server receives concurrent requests from many users.
Performance depends on GPU utilization, KV cache management, batching behavior, and hardware.
A single sequential benchmark gives you "how fast is one request" — it tells you nothing about
how the system behaves under load, how latency degrades at high concurrency, or how much VRAM
different configurations consume.

This project provides:
- Controlled, reproducible experiments that change exactly one variable at a time
- Asynchronous concurrent load generation (not sequential)
- Accurate TTFT / TPOT / E2E measurements from streaming responses
- GPU monitoring alongside the workload (utilization + VRAM)
- A testing framework so the measurement code itself is verified correct

---

## 2. Why vLLM?

vLLM introduced two key innovations that make it the industry standard for LLM serving:

**PagedAttention**: Instead of pre-allocating a contiguous block of GPU memory per request
(which leads to fragmentation and wasted VRAM), vLLM manages KV cache memory in fixed-size
"pages" — similar to how an OS manages virtual memory. This allows many more concurrent
requests to share the GPU efficiently.

**Continuous batching** (also called iteration-level scheduling): Traditional inference systems
wait for all requests in a batch to finish before starting the next batch. vLLM processes
requests at the granularity of individual decode steps — as soon as one request finishes,
the freed slot is immediately filled by a new request. This dramatically improves GPU
utilization when requests have different output lengths.

Both of these are implemented inside vLLM. I implemented the benchmarking and profiling
framework that measures the effects of these features.

---

## 3. How does transformer inference work?

A transformer processes a sequence in two phases:

**Prefill phase**: The entire input prompt is processed in one forward pass.
All tokens attend to all other tokens (self-attention), producing the first output token
and populating the KV cache for all input positions.

**Decode phase**: One token is generated per step. Each step:
1. Takes the last generated token as input.
2. Attends to all previous tokens via the KV cache (no recomputation needed).
3. Produces the next token via softmax over the vocabulary.

The total generation cost is:
- Prefill: O(n²) in sequence length (quadratic attention over input)
- Decode: O(n) per step for a sequence of n tokens (linear — KV cache avoids recomputation)

---

## 4. Prefill vs Decode

| | Prefill | Decode |
|---|---|---|
| What happens | Process entire prompt in parallel | Generate one token per step |
| Compute pattern | Compute-bound (matrix multiplications) | Memory bandwidth-bound |
| Scales with | Input length (quadratic) | Batch size × model size |
| Duration | Short for small inputs; grows with n | Repeated for every output token |
| Sets TTFT | Yes — TTFT is dominated by prefill time | No |

The key insight: **prefill is parallelizable across the input tokens** (like training).
**Decode is sequential** — each token depends on the previous one.

---

## 5. What is TTFT?

**Time to First Token** = the time from when the client sends the request to when the
first output token arrives.

```
TTFT = t_first_token - t_request_start
```

TTFT captures:
- Network latency (client → server)
- Queue wait time (if the server is busy)
- Prefill computation time (the dominant factor for long prompts)

TTFT is what users perceive as "response delay" in chat interfaces. A system can have
high throughput but poor user experience if TTFT is high.

In this project, TTFT is recorded in `client.py` as the timestamp of the first
non-empty SSE chunk arriving from the streaming API.

---

## 6. What is TPOT?

**Time Per Output Token** = the average time between consecutive output tokens after
the first token.

```
TPOT = (t_completion - t_first_token) / (n_output_tokens - 1)
```

Valid only when `n_output_tokens >= 2`. TPOT measures decode phase throughput.
It is largely independent of input length (once the KV cache is built) but
strongly affected by:
- Model size (larger model → more compute per token)
- Batch size (larger batch → better GPU utilization, potentially lower per-token cost)

TPOT translates directly to "how smooth does streaming feel" — a TPOT of 50ms means
~20 tokens/second, which is comfortable to read. A TPOT of 200ms means ~5 tokens/second,
which feels slow.

---

## 7. Why measure p95/p99 rather than just mean?

Mean latency tells you the average experience. Tail latency (p95, p99) tells you the
worst experience for 5% or 1% of users.

In production systems with SLAs (e.g., "p99 latency < 500ms"), mean latency is
insufficient. A system with mean=100ms and p99=2000ms is often unacceptable even
though it looks good on average.

Under load, latency distributions are typically right-skewed (long tail):
- Most requests complete quickly (good batching)
- A small fraction experiences high queueing latency (server saturated)

p99 captures the worst 1% — these are often users who complain.

---

## 8. Latency vs Throughput trade-off

These are in fundamental tension:

- **High throughput** requires large batches: many requests processed together.
  But large batches mean individual requests wait longer before execution starts → higher latency.

- **Low latency** requires processing requests immediately with small batches.
  But small batches under-utilize the GPU → lower throughput.

The optimal operating point depends on the use case:
- Interactive chat: minimize TTFT (low concurrency, small batches)
- Batch processing: maximize tokens/second (high concurrency, large batches)
- Production API: find the concurrency level where throughput is near-maximum
  but p95 latency is still within SLA

The concurrency sweep experiment is designed to empirically find this frontier.

---

## 9. What is continuous batching?

Traditional (static) batching: the server waits until it has a full batch of N requests,
then processes all N together, then starts the next batch.

Problem: if requests have different output lengths, shorter requests "block" on longer ones.
A request that needs 10 tokens must wait for a request needing 500 tokens to finish.
GPU is idle for all requests while the long one generates.

**Continuous batching** (vLLM's approach): the server operates at the granularity of
individual decode steps. After each step:
1. Finished requests are removed from the batch.
2. New waiting requests immediately fill the freed slots.
3. The batch composition changes dynamically at every step.

Result: the GPU is always working at maximum capacity (or close to it).
No request blocks on another.

**Important**: I did not implement continuous batching. vLLM implements it.
I implemented the benchmarking framework that measures its effects by sending
concurrent requests and observing throughput and latency.

---

## 10. What is a KV cache?

During autoregressive generation, the model computes key (K) and value (V) tensors
for every token in the context at every layer of the transformer.

Without caching: generating token T+1 would require re-computing K and V for
tokens 0 through T — O(T) computation per step → O(T²) total. This is unusable.

With KV caching: after computing K/V for token T at step T, store them in GPU memory.
At step T+1, look up the cached K/V tensors instead of recomputing.
Each decode step only requires computing K/V for the ONE new token.
Total compute: O(T) instead of O(T²).

**Memory cost**: storing K and V tensors for every token at every layer:
```
kv_bytes_per_token = 2 × n_layers × n_heads × head_dim × bytes_per_dtype
```

Worked example, from the formula rather than from a run in this repo.
LLaMA-2-7B in fp16 has 32 layers, 32 heads, and head dim 128:

```
kv_bytes_per_token = 2 × 32 × 32 × 128 × 2 = 524,288 bytes ≈ 0.5 MB
```

One 4096-token sequence is about 2 GB of KV cache. The default model in this
repo, OPT-125M in fp16 (12 layers, 12 heads, head dim 64), is much smaller:

```
kv_bytes_per_token = 2 × 12 × 12 × 64 × 2 = 36,864 bytes ≈ 36 KB
```

---

## 11. Why does context length matter so much?

Two reasons:

1. **Prefill cost**: O(n²) attention during prefill means TTFT scales quadratically
   with input length. Doubling the prompt can more than double TTFT.

2. **KV cache memory**: Every token in the context requires KV tensors in GPU memory.
   Longer contexts → more VRAM → fewer requests can be served concurrently
   → lower throughput.

vLLM's PagedAttention mitigates the memory issue by avoiding pre-allocation
and allowing pages to be evicted when necessary, but the fundamental memory
scaling with context length is a physical constraint.

---

## 12. What is quantization?

Quantization represents model weights in lower-precision formats (INT8, INT4)
instead of FP16 or FP32. This reduces:
- Model weight memory: 2× (INT8 vs FP16) or 4× (INT4 vs FP16)
- Potentially: memory bandwidth per decode step

But introduces:
- Numerical error (weights are rounded to the nearest quantized value)
- Dequantization overhead at runtime (weights must be converted back to FP16
  for actual computation on most hardware)

**Important caveat**: quantization does NOT always improve latency. On some GPUs,
the dequantization overhead cancels out the memory savings. The experiment
measures the actual trade-off rather than assuming improvement.

Quality: quantization can degrade model output quality. The quantization experiment
includes human-inspectable prompts as a sanity check — not automated pass/fail.

---

## 13. FP32 vs FP16 vs BF16

| Format | Bits | Exponent | Mantissa | Bytes | Notes |
|---|---|---|---|---|---|
| FP32 | 32 | 8 | 23 | 4 | Universal; slow on tensor cores |
| FP16 | 16 | 5 | 10 | 2 | Fast on Volta+; limited range (max ≈ 65504) |
| BF16 | 16 | 8 | 7 | 2 | Ampere+ only; same range as FP32; preferred for training |

**For inference**: FP16 and BF16 are roughly equivalent in quality for most LLMs.
BF16 is preferred for models trained with BF16 (e.g., LLaMA-2, Mistral).
FP16 is more widely supported (older GPUs).

**Memory**: FP16/BF16 use 2 bytes/element vs FP32's 4 bytes.
A 125M parameter model: ~250 MB in FP16, ~500 MB in FP32.

---

## 14. GPU Utilization

GPU utilization (as reported by NVML/nvidia-smi) is the percentage of time the GPU
streaming multiprocessors (SMs) are executing at least one CUDA kernel.

100% utilization means the GPU is always busy — this is the target for throughput-optimized workloads.
Low utilization means the GPU is waiting (for memory, for CPU, for new requests).

LLM inference utilization varies:
- Prefill phase: high utilization (dense matrix multiplications)
- Decode phase (small batches): often low utilization (memory bandwidth-bound,
  SM capacity wasted)
- Decode phase (large batches via continuous batching): higher utilization

This is why concurrency improves GPU utilization up to the saturation point.

---

## 15. CUDA OOM — Causes and Diagnosis

**Causes**:
1. Model weights too large for available VRAM
2. KV cache exceeds available VRAM (long sequences × large batch × large model)
3. Activation memory spikes (large batch × large hidden dim)
4. CUDA runtime fragmentation (freed memory not reused efficiently)
5. Other processes holding GPU memory (check with `nvidia-smi`)

**Diagnosis steps**:
```bash
# Check which process holds memory
nvidia-smi --query-compute-apps=pid,used_memory --format=csv

# Check PyTorch allocation (inside your process)
python -c "import torch; print(torch.cuda.memory_summary())"

# Read the OOM error message carefully:
# "Tried to allocate X GiB" tells you which allocation failed
```

**Remediation**:
1. Reduce `--gpu-memory-utilization` (leave more headroom)
2. Reduce `--max-model-len` (smaller KV cache budget)
3. Reduce concurrency (fewer simultaneous KV caches)
4. Use quantization (smaller model weights)
5. Use a smaller model

---

## 16. Why asynchronous benchmarking?

A sequential benchmark (send → wait → send → wait) measures how fast the server
handles ONE request at a time. It tells you nothing about:
- How the server behaves under concurrent load
- Whether GPU is utilized efficiently under load
- How latency changes as the queue fills

An async benchmark using `asyncio.Semaphore` with concurrency=N means at most N
requests are in-flight simultaneously — accurately simulating N concurrent users.

The key implementation detail: we use `asyncio.Semaphore(concurrency)` around each request.
Without the semaphore, `asyncio.gather()` would fire ALL requests simultaneously regardless
of the concurrency setting.

---

## 17. Why does concurrency initially improve GPU utilization?

At concurrency=1, the GPU is mostly idle during decode:
- Decode step: compute attention for 1 sequence, 1 new token
- Memory bandwidth is the bottleneck, not compute
- GPU SMs are underutilized

At higher concurrency, vLLM batches multiple decode steps together:
- Multiple sequences generate their next token in the same GPU kernel
- More work per kernel → better SM utilization
- Throughput increases

This is the empirical benefit of continuous batching: filling the GPU with more
concurrent requests before the batching overhead or memory pressure becomes a bottleneck.

---

## 18. Why can excessive concurrency increase latency?

Two mechanisms:

1. **Queue buildup**: when the server is saturated, new requests wait in queue.
   TTFT = queue_wait_time + prefill_time. At high concurrency, queue_wait_time dominates.

2. **Memory pressure**: at very high concurrency, the KV cache fills up. vLLM must
   either evict cached pages (causing recomputation) or refuse new requests.
   Either way, latency increases.

The throughput-latency frontier: there is a concurrency level where throughput is
near-maximum but latency is still acceptable. The concurrency experiment is designed
to find this point empirically.

---

## 19. What did vLLM provide?

- The inference engine (GPU kernels, attention computation, sampling)
- PagedAttention memory management
- Continuous batching scheduler
- OpenAI-compatible HTTP API
- Model loading and weight management
- Quantization support (AWQ, GPTQ, bitsandbytes)
- Prefix caching (PagedAttention-based KV block reuse)

**I did not implement any of the above.**

---

## 20. What did I personally implement?

- The asynchronous benchmark client (`benchmark/client.py`): httpx + asyncio.Semaphore,
  SSE streaming parser, TTFT/TPOT/E2E timestamp recording
- The workload generator (`benchmark/workload.py`): deterministic prompt generation,
  shared-prefix workloads for caching experiments
- The metrics module (`benchmark/metrics.py`): all formula implementations with
  explicit documentation, numpy-based percentile calculation, BenchmarkSummary aggregation
- The GPU monitor (`profiling/gpu_monitor.py`): background NVML polling thread,
  thread-safe sample collection, aggregate stats
- The memory profiler (`profiling/memory_profiler.py`): VRAM snapshots, deltas,
  KV cache size estimation formulas, OOM heuristic detection
- The server config system (`server/server_config.py`): Pydantic validation,
  GPU capability detection, vLLM CLI builder
- All experiment runners (`experiments/*.py`): sweep orchestration, comparison tables
- The analysis pipeline (`analysis/analyze_results.py`, `analysis/plot_results.py`)
- The test suite (`tests/`): 73 unit tests for the measurement code, config preflight, and result aggregation. CI runs them on every push. That count is the size of the suite, not a performance result
- All configuration (`configs/*.yaml`) with explicit hypotheses and controlled-variable docs
- The README, which describes the framework and states that no measured benchmark numbers are checked in

---

## 21. What experiment failed and why?

> This section will be completed after running experiments on GPU hardware.
> Honest answer: I have not fabricated results. The framework is implemented
> and ready to run. Failures (if any) will be documented here with root cause analysis.

Known risks before running:
- **Quantization (bitsandbytes INT8)**: may not be supported in vLLM 0.5.4 for OPT-125M.
  The experiment is written to skip unsupported configs gracefully.
- **BF16 on older GPU**: automatically detected and skipped.
- **High concurrency OOM**: at concurrency=32 with long sequences, VRAM may be exhausted.
  The experiment records failures and does not crash the framework.

---

## 22. What would I improve for production?

1. **Request rate control**: current benchmark sends at maximum rate.
   Production should use Poisson-distributed arrivals to model real traffic.

2. **Multi-GPU benchmarking**: tensor parallelism (TP=2, TP=4) is common in production.
   This requires multi-GPU server config and is not covered in v0.1.

3. **Quality regression testing**: any serving change should also run a quality check
   (e.g., compare outputs on a fixed evaluation set before/after).

4. **Continuous integration**: run a baseline benchmark on every code change.
   Fail CI if p95 latency regresses by more than 10%.

5. **Prometheus + Grafana**: expose vLLM metrics to a time-series database and
   build a real-time dashboard rather than post-hoc analysis.

6. **Speculative decoding**: vLLM supports draft models for speculative decoding.
   Benchmark speedup vs quality trade-off.

7. **Flash Attention 2 / 3**: measure impact of attention kernel variants on
   prefill speed at long context.

8. **Larger, production-representative models**: OPT-125M is convenient but small.
   Mistral-7B or LLaMA-3-8B would expose bottlenecks that tiny models hide.
