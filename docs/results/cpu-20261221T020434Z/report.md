# Benchmark report - suite `cpu-qwen0.5b`

- run id: `20261221T020434Z` (2026-12-21T02:04:34+00:00), seed 1234
- warmup 1, repeats 3, max_new_tokens 32, base model `Qwen/Qwen2.5-0.5B-Instruct`
- **hardware:** Snapdragon(R) X 12-core X1E80100 @ 3.40 GHz | 12C/12T | 31.6 GB RAM | Windows 11 | Python 3.13.15 AMD64 build on ARM64 host | GPU: none
- CPU threads used by torch: 12; Python build: AMD64 build on ARM64 host (x64 emulation - expect slower numbers than native)
- libraries: accelerate 1.16.0, llama-cpp-python 0.3.38, llm-inference-optimization-lab 0.1.0, numpy 2.5.5, psutil 7.2.2, pydantic 2.14.4, torch 2.16.0+cpu, transformers 5.27.1

All numbers below were measured on the hardware above unless a row says **simulated**.

## Quantization / precision

| variant | backend | size MB | peak RSS MB | TTFT p50 s | latency p50 s | latency p95 s | decode tok/s p50 | perplexity | QA acc | agree vs base |
|---|---|---|---|---|---|---|---|---|---|---|
| hf-fp32 | transformers | 1885 | 2787 | 0.30 | 4.14 | 4.15 | 8.1 | 24.47 | 0.88 | 1.00 |
| hf-bf16 | transformers | 942 | 3486 | 1.09 | 5.58 | 7.20 | 6.9 | 24.40 | 0.88 | 0.96 |
| hf-int8-dynamic | transformers | 991 | 5386 | 1.02 | 7.68 | 7.88 | 4.6 | 307.68 | 0.00 | 0.00 |

Not run / errors:

- `gguf-f16` **not_run**: llama.cpp backend failed to initialise on this CPU: [WinError -1073741795] Windows Error 0xc000001d
- `gguf-q8_0` **not_run**: llama.cpp backend failed to initialise on this CPU: [WinError -529697949] Windows Error 0xe06d7363
- `gguf-q4_k_m` **not_run**: llama.cpp backend failed to initialise on this CPU: [WinError -529697949] Windows Error 0xe06d7363
- `gpu-bnb-nf4` **not_run**: requires a CUDA GPU; none detected (CPU-only machine)
- `gpu-gptq-int4` **not_run**: requires a CUDA GPU; none detected (CPU-only machine)
- `gpu-awq-int4` **not_run**: requires a CUDA GPU; none detected (CPU-only machine)

## Batching

Measured static batches (same prompt set, fixed output length):

| variant | batch | latency p50 s | throughput tok/s p50 | decode step s | prefill s |
|---|---|---|---|---|---|
| static-measured-b1 | 1 | 7.20 | 4.4 | 0.214 | 0.563 |
| static-measured-b2 | 2 | 5.97 | 10.7 | 0.161 | 0.971 |
| static-measured-b4 | 4 | 12.74 | 10.0 | 0.349 | 1.928 |
| static-measured-b8 | 8 | 30.38 | 8.4 | 0.911 | 2.143 |

**Simulated** static vs continuous batching under Poisson load, calibrated from the measured step/prefill costs above (not direct measurements):

| policy | req/s | throughput tok/s | latency p50 s | latency p95 s | TTFT p50 s | TTFT p95 s |
|---|---|---|---|---|---|---|
| sim-static | 0.05 | 2.8 | 17.53 | 31.22 | 3.09 | 15.86 |
| sim-static | 0.10 | 5.6 | 25.42 | 113.24 | 8.38 | 47.45 |
| sim-static | 0.20 | 5.6 | 571.79 | 1034.42 | 485.27 | 953.36 |
| sim-static | 0.40 | 5.6 | 815.44 | 1499.38 | 728.92 | 1416.59 |
| sim-continuous | 0.05 | 2.8 | 11.99 | 20.68 | 0.78 | 0.94 |
| sim-continuous | 0.10 | 5.7 | 15.12 | 50.56 | 0.85 | 1.77 |
| sim-continuous | 0.20 | 8.1 | 249.47 | 403.26 | 201.47 | 326.82 |
| sim-continuous | 0.40 | 8.1 | 485.64 | 881.90 | 432.70 | 814.43 |

Not run / errors:

- `vllm` **not_run**: requires a CUDA GPU; none detected (CPU-only machine)

## KV / prefix cache (repeated system prompt)

| variant | cached prefix tokens | TTFT p50 s | TTFT p95 s | speedup | outputs identical |
|---|---|---|---|---|---|
| no-prefix-cache | 0 | 6.893 | 12.809 | - | - |
| prefix-cache | 587 | 0.913 | 1.222 | 7.55 | 1.00 |

## Speculative decoding

| variant | e2e tok/s mean | latency p50 s | acceptance | accepted/step | speedup | output = baseline |
|---|---|---|---|---|---|---|
| baseline [open] | 5.6 | 8.82 | - | - | - | - |
| baseline [grounded] | 4.4 | 10.84 | - | - | - | - |
| draft:HuggingFaceTB/SmolLM2-135M-Instruct [open] | 4.5 | 10.41 | 0.41 | 1.18 | 0.80 | 1.00 |
| draft:HuggingFaceTB/SmolLM2-135M-Instruct [grounded] | 7.0 | 6.88 | 0.93 | 8.60 | 1.59 | 1.00 |
| prompt-lookup:10 [open] | 4.6 | 10.34 | 0.03 | 0.07 | 0.83 | 1.00 |
| prompt-lookup:10 [grounded] | 7.2 | 6.96 | 0.32 | 2.20 | 1.63 | 1.00 |

## Context length

| variant | prompt tokens | TTFT p50 s | decode tok/s p50 | peak RSS MB | KV cache MB (theory) |
|---|---|---|---|---|---|
| ctx-128 | 128 | 1.607 | 5.0 | 3480 | 3.0 |
| ctx-512 | 512 | 4.706 | 5.2 | 3330 | 12.0 |
| ctx-1024 | 1024 | 8.098 | 4.8 | 3399 | 24.0 |
| ctx-2048 | 2048 | 10.153 | 4.7 | 3500 | 48.0 |

## Cost model

Measured rows use this run's throughput; `assumed` rows use the throughput typed into configs/hardware_profiles.yaml and are **not measurements**. All prices are placeholders.

| profile | configuration | tok/s | source | $/hour | util. | $ / 1M output tokens |
|---|---|---:|---|---:|---:|---:|
| this-laptop | hf-fp32 (batch 1) | 8.1 | measured | 0.17 | 50% | 11.65 |
| this-laptop | hf-bf16 (batch 1) | 6.9 | measured | 0.17 | 50% | 13.66 |
| this-laptop | hf-int8-dynamic (batch 1) | 4.6 | measured | 0.17 | 50% | 20.66 |
| this-laptop | fp32 static-measured-b1 | 4.4 | measured | 0.17 | 50% | 21.26 |
| this-laptop | fp32 static-measured-b2 | 10.7 | measured | 0.17 | 50% | 8.82 |
| this-laptop | fp32 static-measured-b4 | 10.0 | measured | 0.17 | 50% | 9.40 |
| this-laptop | fp32 static-measured-b8 | 8.4 | measured | 0.17 | 50% | 11.21 |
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

- quantization: 289.8s wall
- batching: 246.8s wall
- kv_cache: 143.6s wall
- speculative: 233.5s wall
- context: 146.0s wall
