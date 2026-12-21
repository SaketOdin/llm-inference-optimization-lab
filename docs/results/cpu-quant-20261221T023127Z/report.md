# Benchmark report - suite `cpu-qwen0.5b`

- run id: `20261221T023127Z` (2026-12-21T02:31:27+00:00), seed 1234
- warmup 1, repeats 3, max_new_tokens 32, base model `Qwen/Qwen2.5-0.5B-Instruct`
- **hardware:** Snapdragon(R) X 12-core X1E80100 @ 3.40 GHz | 12C/12T | 31.6 GB RAM | Windows 11 | Python 3.13.15 AMD64 build on ARM64 host | GPU: none
- CPU threads used by torch: 12; Python build: AMD64 build on ARM64 host (x64 emulation - expect slower numbers than native)
- libraries: accelerate 1.16.0, llama-cpp-python 0.3.38, llm-inference-optimization-lab 0.1.0, numpy 2.5.5, psutil 7.2.2, pydantic 2.14.4, torch 2.16.0+cpu, transformers 5.27.1

All numbers below were measured on the hardware above unless a row says **simulated**.

## Quantization / precision

| variant | backend | size MB | peak RSS MB | TTFT p50 s | latency p50 s | latency p95 s | decode tok/s p50 | perplexity | QA acc | agree vs base |
|---|---|---|---|---|---|---|---|---|---|---|
| hf-fp32 | transformers | 1885 | 2787 | 0.24 | 3.88 | 4.06 | 8.5 | 24.47 | 0.88 | 1.00 |
| hf-bf16 | transformers | 942 | 3487 | 0.76 | 2.75 | 3.79 | 15.5 | 24.40 | 0.88 | 0.96 |
| hf-int8-dynamic | transformers | 991 | 5387 | 0.16 | 2.08 | 2.29 | 16.5 | 307.68 | 0.00 | 0.00 |
| hf-int8-weight-only | transformers | 862 | 4432 | 0.44 | 8.16 | 8.31 | 4.0 | 24.57 | 0.88 | 0.96 |

Not run / errors:

- `gguf-f16` **not_run**: llama.cpp backend failed to initialise on this CPU: [WinError -1073741795] Windows Error 0xc000001d
- `gguf-q8_0` **not_run**: llama.cpp backend failed to initialise on this CPU: [WinError -529697949] Windows Error 0xe06d7363
- `gguf-q4_k_m` **not_run**: llama.cpp backend failed to initialise on this CPU: [WinError -529697949] Windows Error 0xe06d7363
- `gpu-bnb-nf4` **not_run**: requires a CUDA GPU; none detected (CPU-only machine)
- `gpu-gptq-int4` **not_run**: requires a CUDA GPU; none detected (CPU-only machine)
- `gpu-awq-int4` **not_run**: requires a CUDA GPU; none detected (CPU-only machine)

## Cost model

Measured rows use this run's throughput; `assumed` rows use the throughput typed into configs/hardware_profiles.yaml and are **not measurements**. All prices are placeholders.

| profile | configuration | tok/s | source | $/hour | util. | $ / 1M output tokens |
|---|---|---:|---|---:|---:|---:|
| this-laptop | hf-fp32 (batch 1) | 8.5 | measured | 0.17 | 50% | 11.11 |
| this-laptop | hf-bf16 (batch 1) | 15.5 | measured | 0.17 | 50% | 6.08 |
| this-laptop | hf-int8-dynamic (batch 1) | 16.5 | measured | 0.17 | 50% | 5.74 |
| this-laptop | hf-int8-weight-only (batch 1) | 4.0 | measured | 0.17 | 50% | 23.60 |
| cloud-cpu-8vcpu | (assumed throughput) | 25.0 | assumed | 0.35 | 60% | 6.48 |
| gpu-24gb-class | (assumed throughput) | 1500.0 | assumed | 0.80 | 60% | 0.25 |
| gpu-80gb-class | (assumed throughput) | 5000.0 | assumed | 3.00 | 60% | 0.28 |

API calculator (blended, 3 input tokens per output token; prices are placeholders from configs/api_pricing.yaml):

| API tier | $/1M in | $/1M out | blended $ / 1M output tokens |
|---|---:|---:|---:|
| api-small-tier | 0.25 | 1.25 | 2.00 |
| api-mid-tier | 3.00 | 15.00 | 24.00 |
| api-frontier-tier | 5.00 | 25.00 | 40.00 |

## Notes

- quantization: 212.4s wall
