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

**What surprised you?**
PyTorch dynamic int8 was the fastest variant in one run and completely broke Qwen2.5-0.5B: perplexity
24.5 -> 307.7, QA accuracy 0/24. Weight-only int8 was near-lossless (24.6), so per-tensor dynamic
*activation* quantization is the culprit, not 8-bit weights. Qwen2.5's large activation outliers are
a likely reason, though I did not verify that. Lesson: never ship a speed number without the quality
number next to it. Backends and qconfigs I ruled out are in ADR 0002.

**Why are some of your speed numbers inconsistent between runs?**
The laptop was loaded and torch ran under x64 emulation on ARM. bf16 decode measured 6.9 tok/s in one
run and 15.5 in the next. Quality numbers reproduced exactly. I report both and say speed deltas under
~2x are not reliable on that machine.

**Why did prefix caching help so much?**
TTFT is dominated by prefill, which is linear-to-quadratic in prompt length. With a 587-token
shared system prompt, reusing its KV cache leaves only the user turn to prefill: median TTFT went
from 6.89 s to 0.91 s (7.6x). Correctness check:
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
