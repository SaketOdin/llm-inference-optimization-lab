# llm-inference-optimization-lab

A reproducible benchmarking harness for LLM inference optimizations: **quantization, batching,
KV/prefix caching, speculative decoding and context length**. It measures the speed/cost vs quality
trade-off on **CPU with small open models**. GPU paths (vLLM, bitsandbytes NF4, GPTQ, AWQ) are
implemented, clearly marked **not run here**, and run unchanged on a GPU box.

Every report records the exact hardware (CPU model, cores, RAM, OS, Python build, library versions).
A CI gate checks the report is well-formed and physically sane, and refuses GPU numbers from a
machine without a GPU.

Designed and directed by Saket Gupta; code largely written with Claude (AI pair-programmer).

```mermaid
flowchart LR
    suite[(suite YAML)] --> runner[lio bench]
    runner --> exps[experiments:<br/>quantization, batching,<br/>kv_cache, speculative, context]
    exps --> port{{InferenceEngine port}}
    port --> hf[transformers CPU<br/>fp32 / bf16 / int8<br/>prefix cache, assisted gen]
    port --> gguf[llama.cpp GGUF<br/>F16 / Q8_0 / Q4_K_M]
    port --> gpu[GPU adapters: vLLM, NF4,<br/>GPTQ, AWQ - not run here]
    exps --> sim[batching simulator<br/>calibrated from measured costs]
    runner --> rep[report.json / report.md / PNG charts]
    rep --> gate[lio gate - CI]
    rep --> cost[lio cost - $/1M tokens]
    rep --> serve[FastAPI server + Prometheus<br/>serves the best CPU config]
```

## What is measured

| technique | how (CPU) | metrics |
|---|---|---|
| quantization / precision | HF fp32, bf16, PyTorch dynamic int8, weight-only int8; llama.cpp GGUF F16/Q8_0/Q4_K_M | size, peak RSS, TTFT, p50/p95 latency, decode tok/s, perplexity, QA accuracy, answer agreement vs baseline |
| batching | HF static batches (measured) + static vs continuous scheduling (simulated, calibrated with the measured step costs) | throughput vs latency curves, TTFT p50/p95 under Poisson load |
| KV / prefix cache | reuse `past_key_values` of a shared system prompt | TTFT with vs without, output identity |
| speculative decoding | HF `assistant_model` (SmolLM2-135M drafting for 360M) and prompt-lookup decoding | acceptance rate, accepted tokens/step, speedup (including slowdowns), output identity |
| context length | 128 to 2048 prompt tokens | TTFT (prefill), decode tok/s, peak RSS, theoretical KV size |
| cost | `$ / 1M tokens = $/h / (tok/s x 3600 x utilization) x 1e6` | measured vs assumed rows kept apart; API comparison is a parameterised calculator |

## Results: one real CPU run on the author's laptop

**Hardware (recorded by the harness):** Qualcomm Snapdragon X Elite X1E80100 (12 cores, Windows-on-ARM),
31.6 GB RAM, Windows 11, **no GPU**. Python 3.13.15 is an **x64 build running under ARM64 emulation**,
with torch 2.16.0+cpu (12 threads) and transformers 5.27.1. Suite `configs/suites/cpu.yaml`, seed 1234,
1 warmup + 3 repeats, greedy decoding. Data: the bundled `data/ppl_sample.txt` (256 tokens) and the 24
items in `data/qa.jsonl`.

> **Read the speed numbers with care.** The laptop was running other workloads (CPU load reported
> 100% before the run), and torch ran under x64 emulation. **Quality numbers reproduced exactly
> across runs. Speed numbers did not:** bf16 decode was 6.9 tok/s in the first run and 15.5 tok/s in the
> rerun. Treat speed differences under ~2x as noise here. The full JSON (with stdev/min/max) and the
> Markdown reports are committed in [`docs/results/`](docs/results/).

### Quantization / precision: Qwen2.5-0.5B-Instruct

Run `20261221T023127Z` ([report](docs/results/cpu-quant-20261221T023127Z/report.md)), 32 new tokens:

| variant | size MB | TTFT p50 s | decode tok/s p50 | perplexity | QA acc (24) | agreement vs fp32 |
|---|---:|---:|---:|---:|---:|---:|
| fp32 (baseline) | 1885 | 0.24 | 8.5 | 24.47 | 0.88 | 1.00 |
| bf16 | 942 | 0.76 | 15.5 | 24.40 | 0.88 | 0.96 |
| int8 dynamic (W8A8, `quantize_dynamic`) | 991 | 0.16 | 16.5 | **307.68** | **0.00** | 0.00 |
| int8 weight-only (W8A32, per-channel) | 862 | 0.44 | 4.0 | 24.57 | 0.88 | 0.96 |
| llama.cpp GGUF F16 / Q8_0 / Q4_K_M | - | - | - | - | - | not run (see below) |
| bitsandbytes NF4, GPTQ-Int4, AWQ-Int4 | - | - | - | - | - | not run: GPU only |

![quantization](docs/results/cpu-quant-20261221T023127Z/quantization.png)

- **The most important result is a quality one.** PyTorch dynamic int8 looked like the fastest option
  here, but it **destroyed the model**: perplexity went from 24.5 to 307.7 and accuracy fell to 0/24
  (the model answers with fragments like "Which planet is known"). Keeping `lm_head` in fp32, using
  per-channel weight scales, or switching the quantized backend did not fix it. **Weight-only int8 was
  near-lossless** (perplexity +0.4%). So the *activation* quantization is the problem, not 8-bit
  weights; Qwen2.5's large activation outliers are a likely cause, but that was not verified. See [ADR 0002](docs/adr/0002-quantization-quality-vs-speed.md).
  The pure-PyTorch weight-only path dequantizes on every call, so it is smaller but slower; making it fast needs a fused
  kernel (llama.cpp Q8_0, torchao).
- bf16 halves the weights with no measurable quality change; whether it is faster on this CPU was not
  stable between runs (6.9 vs 15.5 tok/s).
- **llama.cpp did not run on this laptop:** the prebuilt x64 CPU wheel of `llama-cpp-python` 0.3.38
  installed, but `llama_backend_init` crashed with `0xc000001d` (illegal instruction) under x64
  emulation. The GGUF files downloaded fine and the adapter is unchanged; on any x86-64 Linux/Windows
  machine (or a native ARM64 Python) the same suite runs those rows. They appear as `not_run`
  with the error in the report.

### KV / prefix cache: repeated 587-token system prompt

Run `20261221T020434Z` ([report](docs/results/cpu-20261221T020434Z/report.md)), Qwen2.5-0.5B fp32, 3 queries x 3 repeats:

| | TTFT p50 s | TTFT p95 s | output identical |
|---|---:|---:|---:|
| no prefix cache | 6.89 | 12.81 | - |
| prefix cache (`past_key_values` reused) | **0.91** | 1.22 | 100% |

**7.6x lower median TTFT** with byte-identical greedy outputs. The cache is built once in a single
prefill; the server does this at startup.

![kv cache](docs/results/cpu-20261221T020434Z/kv_cache.png)

### Speculative decoding: SmolLM2-360M target, SmolLM2-135M draft

Same run, 48 new tokens:

| proposer | prompt | acceptance | accepted / verify step | speedup vs target alone | output identical |
|---|---|---:|---:|---:|---:|
| draft model 135M | open-ended | 0.41 | 1.2 | **0.80x** (slower) | yes |
| draft model 135M | input-grounded | 0.93 | 8.6 | 1.59x | yes |
| prompt lookup (10) | open-ended | 0.03 | 0.1 | **0.83x** (slower) | yes |
| prompt lookup (10) | input-grounded | 0.32 | 2.2 | 1.63x | yes |

On CPU, speculation **slowed down** open-ended generation, as expected
([ADR 0003](docs/adr/0003-speculative-decoding-on-cpu.md)). It only paid off when the output copied
the input (rewrite/extract tasks). There, the no-extra-model prompt-lookup proposer did as well as the draft model.

### Batching: measured static batches, Qwen2.5-0.5B fp32, 32 new tokens

| batch | latency p50 s | throughput tok/s p50 |
|---:|---:|---:|
| 1 | 7.20 | 4.4 |
| 2 | 5.97 | 10.7 |
| 4 | 12.74 | 10.0 |
| 8 | 30.38 | 8.4 |

On this CPU, throughput peaks at batch 2, and larger batches only add latency: the cores are already
saturated, so per-step cost grows almost linearly with batch size. (Batch-1 here is slower than the
batch-1 decode in the quantization table, run to run, which is another sign of the background load.)

**Simulated** (calibrated with the step/prefill costs above, 200 Poisson requests, 16-96 output
tokens, max batch 8). These are a model, not measurements:

| req/s | static TTFT p50 s | continuous TTFT p50 s | static throughput | continuous throughput |
|---:|---:|---:|---:|---:|
| 0.05 | 3.09 | 0.78 | 2.8 tok/s | 2.8 tok/s |
| 0.10 | 8.38 | 0.85 | 5.6 tok/s | 5.7 tok/s |
| 0.20 | 485 | 201 | 5.6 tok/s | 8.1 tok/s |

Continuous batching cuts time-to-first-token by 4-10x below saturation. Both schedulers collapse once arrivals
exceed what one laptop CPU can serve (~0.1-0.15 req/s for this workload).

![batching](docs/results/cpu-20261221T020434Z/batching_simulated.png)

### Context length: Qwen2.5-0.5B fp32

| prompt tokens | 128 | 512 | 1024 | 2048 |
|---|---:|---:|---:|---:|
| TTFT p50 s | 1.61 | 4.71 | 8.10 | 10.15 |
| decode tok/s p50 | 5.0 | 5.2 | 4.8 | 4.7 |
| theoretical KV cache MB (fp32) | 3 | 12 | 24 | 48 |

Prefill time grows with prompt length while decode speed barely moves. At this size the KV cache is tiny next to the 1.9 GB of weights
(Qwen2.5 uses grouped-query attention with 2 KV heads), so peak RSS stayed at ~3.3-3.5 GB at all lengths.

### Cost (calculator; prices are placeholders)

With the placeholder laptop price ($0.17/h amortised, 50% utilisation, `configs/hardware_profiles.yaml`), the
measured throughputs above work out to **$8.8 per 1M output tokens** (fp32, batch 2, 10.7 tok/s) up to
**$21** (batch 1, 4.4 tok/s). GPU rows in the cost table use **assumed** throughput and are labelled `assumed`;
API rows are a parameterised calculator with placeholder prices. Nothing in the cost table is a GPU or
API measurement. Run `lio cost --report docs/results/cpu-20261221T020434Z/report.json` with your own prices.

### What is real, simulated or not run

| | status |
|---|---|
| CPU numbers above (HF transformers fp32/bf16/int8 dynamic/int8 weight-only, prefix cache, speculative, context, static batching) | **measured** on the hardware above |
| static vs continuous batching under load | **simulated**, calibrated from measured costs |
| llama.cpp GGUF F16/Q8_0/Q4_K_M | implemented; **not run** (backend crash under x64 emulation on this laptop) |
| vLLM, bitsandbytes NF4, GPTQ, AWQ | implemented; **not run** (no GPU) |
| API prices, GPU throughput in the cost table | **placeholders / assumptions**, labelled as such |
| FastAPI server | run locally with the real bf16 Qwen2.5-0.5B + prefix cache for a 4-request smoke load test (2 clients, 16 tokens: server TTFT p50 0.75 s, 6.7 tok/s aggregate); not a load benchmark |
| Docker image, k8s manifests, dev container | written, **not built or deployed** locally (Docker daemon off); CI builds the image |
| Claude / any LLM API | not used by this project |

## GPU results: not run, and how to run them

No GPU was available, so there are **no GPU numbers anywhere in this repo**. The gate enforces this:
a row that claims a CUDA measurement on a machine whose hardware record says `gpu: none` fails CI.
The GPU paths are implemented in [`lio/engines/gpu.py`](lio/engines/gpu.py):

- `bnb_4bit_engine`: bitsandbytes NF4 4-bit weights with fp16 compute (double quantization);
- `prequantized_engine`: GPTQ-Int4 / AWQ-Int4 checkpoints (`Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4`, `-AWQ`);
- `VLLMEngine`: PagedAttention + continuous batching, `enable_prefix_caching`, `max_num_seqs`,
  optional `speculative_config`, prompt-logprob perplexity.

To produce GPU results on a CUDA machine (Linux, recent NVIDIA driver):

```bash
pip install -e ".[ml,gpu,dev]"                       # torch with CUDA from the default index
lio hardware                                         # confirm "gpu" shows your card
lio bench --suite configs/suites/gpu.yaml --out reports/gpu
lio gate  --report-dir reports/gpu --require quantization batching
lio cost  --report reports/gpu/report.json           # then add a "measured" GPU profile with its $/h
```

`configs/suites/gpu.yaml` runs the GPU quantization variants and the vLLM batching sweep (batch 1-64).
The CPU suite also runs on a GPU box: its CPU variants stay CPU, and its GPU variants then actually run.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[ml,dev]"                                # add ,gguf for llama.cpp

lio hardware                                              # what will be recorded
lio bench --suite configs/suites/smoke.yaml --out reports/smoke    # ~2-3 min, SmolLM2-135M
lio gate  --report-dir reports/smoke --require quantization batching kv_cache speculative context
lio bench --suite configs/suites/cpu.yaml --out reports/cpu        # the README run (~18 min on the laptop below)
lio cost  --report reports/cpu/report.json               # $/1M tokens from measured throughput
lio cost  --tps 40 --hourly 0.35 --utilization 0.6        # calculator for hardware you did not measure
```

Models are public Hugging Face repos that need no account; downloads are cached in
`~/.cache/huggingface`. Nothing generated (reports, models) is committed except the evidence for the
README numbers in `docs/results/`.

### Serve the best CPU config

```bash
LIO_SERVE_ENGINE=hf LIO_SERVE_PRECISION=bf16 uvicorn lio.main:app   # LIO_SERVE_ENGINE=fake needs no model
python scripts/loadtest.py --url http://localhost:8000 --concurrency 2 --requests 3
curl localhost:8000/metrics | grep lio_
```

The default served config is **bf16 + prefix cache**. In the README run bf16 matched fp32 quality
(perplexity 24.40 vs 24.47, same QA accuracy) with half the weight memory; dynamic int8 is excluded
because it broke the model. The server warms the KV cache of its system prompt at startup and
serialises generation behind one lock. Configuration is `LIO_`-prefixed environment variables (`.env.example`).
`docker-compose.yml` adds Prometheus; `deploy/k8s/` has Deployment/Service/HPA/PDB manifests.

## Run in a dev container

Open the folder in VS Code and choose **Reopen in Container** (or use GitHub Codespaces). The image is
`mcr.microsoft.com/devcontainers/python:1-3.12-bookworm`; `postCreateCommand` creates a venv at
`/home/vscode/.venv`, installs CPU torch and `-e ".[ml,dev]"`. No services are needed. Then run
`pytest -q` or `make smoke`. `.github/workflows/devcontainer.yml` builds the container and runs the
tests in CI.

## Design decisions

- **One port, many adapters** (`lio/ports.py`, `lio/container.py`): each technique is an engine
  configuration, so every variant is measured by identical code.
- **Real TTFT**: a streamer timestamps every emitted token; no estimates. ([ADR 0001](docs/adr/0001-measurement-methodology.md))
- **Warmup, repeats, p50/p95 + stdev**, per-shape warmup for batching, greedy decoding with
  `repetition_penalty=1.0`, fixed output length for speed comparisons.
- **Quality is measured with speed**: perplexity delta and QA accuracy/agreement vs the baseline. ([ADR 0002](docs/adr/0002-quantization-quality-vs-speed.md))
- **Speculative decoding reported honestly**, including slowdowns. ([ADR 0003](docs/adr/0003-speculative-decoding-on-cpu.md))
- **Cost model never mixes measured and assumed throughput**; all prices are placeholders. ([ADR 0004](docs/adr/0004-cost-model-assumptions.md))
- **Batching: measure what runs here, simulate the scheduler**, flag simulated rows. ([ADR 0005](docs/adr/0005-batching-measurement-vs-simulation.md))
- **Unavailable variants become `not_run` rows with a reason**, never silent gaps or invented numbers.
- **CI gate = invariants, not thresholds** (CI hardware varies): TTFT <= latency, p50 <= p95, finite
  perplexity, accuracy in [0,1], simulated rows flagged, no CUDA rows on a GPU-less machine.

More: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md).

## CI

`.github/workflows/ci.yml` (push and pull_request): ruff + format check, mypy, unit/harness/API tests
without torch, real-engine tests on a tiny random model, the **smoke benchmark + evaluation gate**
on SmolLM2-135M with Hugging Face downloads cached by `actions/cache`, and a Docker build with a
container integration test (fake engine). No performance thresholds.

## License

MIT, see [LICENSE](LICENSE).
