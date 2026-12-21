# ADR 0005: Batching - measure what we can, simulate the scheduler

## Status
Accepted

## Context
Continuous batching (vLLM, TGI) is the biggest serving-throughput win on GPUs, but it needs a
scheduler and paged KV cache that HF `generate` does not have, and vLLM does not run on this
CPU-only Windows laptop.

## Decision
- **Measure** static batches on CPU with HF `generate` at batch sizes 1..8: latency, throughput, and
  derived per-step decode cost and prefill cost per batch size.
- **Simulate** static vs continuous (iteration-level) scheduling under Poisson arrivals with a
  discrete-event model whose step and prefill costs are the *measured* ones. Rows and charts are
  flagged `simulated`.
- Provide a **vLLM adapter** (`enable_prefix_caching`, `max_num_seqs`) that runs the same measured
  sweep on a GPU box; on CPU it is recorded as `not_run`.

## Consequences
- The simulation ignores padding cost differences, memory limits and chunked-prefill details; it
  shows scheduling behaviour (queueing, head-of-line blocking), not exact numbers.
- If the step cost grows almost linearly with batch size (as it can on a saturated CPU), batching
  buys little throughput; the measured curve shows whether that is the case here.
