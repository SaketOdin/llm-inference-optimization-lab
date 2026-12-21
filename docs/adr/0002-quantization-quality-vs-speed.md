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

## Finding that changed the variant list
The first CPU run showed PyTorch dynamic int8 (`quantize_dynamic`: int8 weights **and** int8
activations quantized per call with a per-tensor scale) collapsing Qwen2.5-0.5B quality: perplexity
rose about 12x and QA accuracy fell to zero. Diagnosis, all on the same 256-token sample:

- keeping `lm_head` in fp32 did not fix it (`int8-dynamic-body`, still kept as an option);
- per-channel weight scales did not fix it, and neither did switching the quantized backend
  (x86 / fbgemm / onednn), so it is not a single-kernel bug;
- **weight-only int8** (per-channel int8 weights, fp32 activations; `int8-weight-only`) matched fp32
  perplexity within 0.5%.

So in this setup the 8-bit weights are fine and the per-tensor dynamic *activation* quantization is
what breaks the model. Qwen2.5 is known to have large activation outliers, which would explain this,
but we did not verify that directly. Decision: keep `int8-dynamic` in the suite as the cautionary
row and add `int8-weight-only`. The pure-PyTorch weight-only path dequantizes on every call, so it
saves memory but not time. Fast weight-only int8 on CPU needs a fused kernel (llama.cpp Q8_0,
torchao, ONNX Runtime MatMulNBits). The quality gate in a real deployment would have caught this.
That is why the harness never reports speed without quality next to it.
