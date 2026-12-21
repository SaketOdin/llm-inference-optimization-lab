# ADR 0001: Measurement methodology

## Status
Accepted

## Context
LLM latency on a laptop is noisy: thermal throttling, background processes, first-call kernel
selection and lazy allocation all distort single measurements. The benchmark has to give numbers
that can be reproduced and whose uncertainty is visible.

## Decision
- **Warmup:** every timed configuration runs `warmup` untimed calls first. For batching, each batch
  size is warmed up separately, because the first call at a new tensor shape is slow. (An early run
  without per-shape warmup produced a batch-1 decode step 10x slower than batch 2.)
- **Repeats:** `repeats` timed calls; we report mean, stdev, p50, p95, min and max. Percentiles use
  linear interpolation (numpy's default) so small-n results are reproducible.
- **TTFT is measured, not derived:** a streamer timestamps every chunk of tokens that `generate`
  emits; TTFT is wall time from the call (including tokenization) to the first new token.
- **Fixed output length for speed:** throughput comparisons suppress EOS (`min_new_tokens`) so every
  variant decodes the same number of tokens. Quality tasks do not.
- **Greedy decoding everywhere** with `repetition_penalty=1.0` (model cards often ship a penalty and
  sampling defaults in `generation_config`; they would make variants non-comparable).
- **Memory:** a background thread samples process RSS every 10 ms. RSS is process-wide, so we report
  both peak RSS and delta from the start of the step.
- **Every report embeds the hardware record:** CPU model, cores, RAM, OS, Python build architecture
  (an x64 Python under emulation on an ARM laptop is flagged), torch thread count and library versions.
- **Seeds:** the suite seed drives the simulator's arrivals and torch's RNG; greedy decoding makes
  generation deterministic anyway.

## Consequences
- p95 over 3 repeats is close to the max; it describes this run, not a tail-latency SLO. Raise
  `repeats` for tighter estimates; the CPU suite keeps it at 3 to stay within minutes.
- Numbers are only comparable within one report (same machine, same load). The README labels each
  number with hardware, suite and seed, and notes background load where we saw it.
- The CI gate checks invariants (TTFT <= latency, p50 <= p95, finite values), never thresholds.
