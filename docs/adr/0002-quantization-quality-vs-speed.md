# ADR 0002: Quantization - what to compare and how to judge quality

## Status
Accepted

## Context
"Quantize to go faster" is not automatic on CPU. The speed depends on whether the kernels for the
lower-precision type are fast on *this* CPU, and the quality loss depends on the model size (small
models lose more). We need a comparison that shows both sides.

## Decision
- Variants behind one port: HF **fp32** (baseline), **bf16**, PyTorch **dynamic int8** (Linear layers
  quantized, activations quantized on the fly), llama.cpp **GGUF F16 / Q8_0 / Q4_K_M**, and GPU-only
  **bitsandbytes NF4, GPTQ-Int4, AWQ-Int4** adapters (not run here).
- Per variant: size of the serialized weights, peak RSS, TTFT, latency p50/p95, decode tokens/sec.
- Quality uses two signals, both against the first successful variant (the baseline):
  - **perplexity** on a bundled text sample (same tokenizer, so comparable), as `ppl_delta_pct`;
  - **task accuracy** on 24 bundled multiple-choice items plus **answer agreement** with the
    baseline. Agreement catches drift even when accuracy is flat.
- "Size" is the size of `torch.save(state_dict)` for HF variants and the file size for GGUF.
  Dynamic int8 leaves the embedding table in fp32, so the size drop is less than 4x.

## Consequences
- 24 QA items is tiny (one item is about 4 points); we report it, but perplexity is the more
  sensitive signal. A real evaluation would use a larger held-out task set.
- HF fp32 vs GGUF F16 compares runtimes as well as precision; the report keeps the backend column
  so the two effects are not confused.
- On the author's laptop the llama.cpp x64 wheel crashed with an illegal-instruction error under
  Windows-on-ARM x64 emulation; those rows are `not_run` with the reason, and the same suite runs
  them unchanged on any x86 machine.
