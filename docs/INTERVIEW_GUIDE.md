# Interview guide

How to walk someone through this project in 5-10 minutes, plus the questions it tends to raise.

## The 60-second pitch
"I built a reproducible harness that measures the speed/cost vs quality trade-off of LLM inference
optimizations: quantization, batching, prefix caching, speculative decoding and context length.
Every technique is a configuration of one engine port, so the metrics are identical across variants.
It records the exact hardware in every report, has a CI gate that checks the reports are well-formed
and physically sane, and a cost model that keeps measured and assumed throughput apart. I had no
GPU, so the GPU paths (vLLM, bitsandbytes, GPTQ/AWQ) are implemented but marked not run, and the
gate fails if anything claims a GPU number on a machine without one."

## Walkthrough order
1. `docs/ARCHITECTURE.md`: one port, many adapters, `container.py` as the composition root.
2. `lio/engines/hf.py`: `TimingStreamer` (real TTFT), prefix-cache reuse via a deep-copied
   `DynamicCache`, the acceptance-rate recorder that wraps transformers' candidate generators.
3. README results: say what surprised you (see below), and point at the hardware label.
4. `lio/simulate.py` + ADR 0005: why batching is half measured, half simulated, and how the two link up.
5. `lio/gate.py`: invariants, not thresholds; the "no GPU numbers without a GPU" rule.
6. `lio/cost.py` + ADR 0004: utilisation dominates; assumed rows are labelled.

## Questions to expect

**Why is TTFT measured with a streamer instead of `max_new_tokens=1`?**
A separate 1-token call measures a different request (different cache state, extra overhead). The
streamer timestamps the real first token of the same call that produces the full output.

**Why can int8 be slower than fp32 on CPU?**
Dynamic quantization quantizes activations on every call, and the speedup depends on the int8 GEMM
kernels for that CPU (fbgemm/oneDNN on x86). Under emulation, or on CPUs without the relevant
instructions, the overhead can outweigh the gain. Memory bandwidth savings matter most for large
models; for 0.5B the embedding table (kept fp32) is a large share of the weights.

**Why did prefix caching help so much?**
TTFT is dominated by prefill, which is linear-to-quadratic in prompt length. With a ~200-400 token
shared system prompt, reusing its KV cache leaves only the user turn to prefill. Correctness check:
greedy outputs with and without the cache are compared (`output_match_rate`).

**Why not just use vLLM?**
It is the right answer on a GPU, and the adapter is there. It does not run on a CPU-only Windows
laptop, and I did not want to publish numbers I did not measure.

**Is the speculative-decoding speedup real?**
It is what was measured; see ADR 0003. Draft models rarely help on CPU; prompt lookup helps when the
output copies the input. The report includes acceptance rate and accepted tokens per step, which
explain the speedup or slowdown.

**How do you know the numbers are not noise?**
Warmup, repeats, p50/p95 and stdev in the JSON, and the hardware/load caveats in the README. The
author's laptop was under heavy background load, which shows up as high variance; for decisions you
would rerun on dedicated hardware with more repeats.

**What would you do next?**
Run `configs/suites/gpu.yaml` on a rented GPU; add a larger task-accuracy set; add llama.cpp's
prompt cache and an ONNX Runtime int8 path on a native x86/ARM64 Python; add an SLO-driven
config picker ("cheapest config with p95 TTFT < X and accuracy drop < Y").

## Honest limitations to volunteer
- One laptop, background load, x64 Python under ARM emulation: absolute numbers are pessimistic.
- 24-item QA set: accuracy deltas below ~8 points are noise.
- The batching simulation is a model calibrated with measured costs, not a measurement.
- GPU paths are implemented and unit-tested for their not-run behaviour only.
