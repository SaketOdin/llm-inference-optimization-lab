# Architecture

Hexagonal: experiments depend on one port (`InferenceEngine`); every optimization is an adapter
*configuration*. `lio/container.py` is the only place that maps a variant spec to an adapter.

```mermaid
flowchart LR
    subgraph CLI["lio CLI"]
        bench[lio bench] --> runner
        gate[lio gate]
        cost[lio cost]
    end
    suite[(suite YAML<br/>configs/suites)] --> runner
    runner[runner.py<br/>seed, hardware record] --> exps
    subgraph exps["experiments (one per technique)"]
        q[quantization] & b[batching] & k[kv_cache] & s[speculative] & c[context]
    end
    exps -->|VariantSpec| container[container.py<br/>build_engine]
    container --> port{{InferenceEngine port}}
    port --> hf[HFEngine<br/>fp32 / bf16 / int8-dynamic<br/>prefix cache, assisted gen]
    port --> gguf[LlamaCppEngine<br/>GGUF F16/Q8_0/Q4_K_M]
    port --> gpu[GPU adapters<br/>bnb NF4, GPTQ, AWQ, vLLM<br/><i>not run here</i>]
    port --> fake[FakeEngine<br/>tests / server default]
    b --> sim[simulate.py<br/>static vs continuous<br/>calibrated from measured costs]
    exps --> quality[quality.py<br/>perplexity + QA accuracy]
    exps --> metrics[metrics.py<br/>p50/p95, PeakRSS]
    runner --> report[report.py<br/>JSON + Markdown + PNG]
    report --> gate
    report --> cost
    costcfg[(hardware_profiles.yaml<br/>api_pricing.yaml)] --> cost
```

## Serving path

```mermaid
sequenceDiagram
    participant C as client / scripts/loadtest.py
    participant A as FastAPI (lio.api)
    participant E as HFEngine (best CPU config)
    participant P as Prometheus
    Note over E: startup: load model, warm_prefix(system prompt)
    C->>A: POST /v1/generate
    A->>E: generate() in a worker thread, under one lock
    E-->>A: text, TTFT, tokens, cached_prefix_tokens
    A-->>C: JSON
    P->>A: GET /metrics (lio_ttft_seconds, lio_generated_tokens_total, ...)
```

## Key modules

| module | role |
|---|---|
| `lio/ports.py` | `InferenceEngine`, `PrefixCachingEngine` protocols |
| `lio/engines/hf.py` | transformers adapter; `TimingStreamer` for real TTFT; acceptance-rate recorder |
| `lio/engines/llamacpp.py` | llama.cpp GGUF adapter (optional extra) |
| `lio/engines/gpu.py` | bitsandbytes / GPTQ / AWQ / vLLM - guarded by `require_cuda()` |
| `lio/experiments/*` | one technique each, returns `VariantResult` rows |
| `lio/simulate.py` | discrete-event batching simulator |
| `lio/gate.py` | CI gate: schema + invariants, no perf thresholds |
| `lio/cost.py` | $/1M tokens; measured vs assumed throughput kept apart |

## Failure semantics

A variant that cannot run on this machine raises `NotRunHere`; the runner records
`status=not_run` with the reason (e.g. "requires a CUDA GPU"). Any other exception is recorded as
`status=error` and the suite continues. The gate fails if a skipped row has no reason, or if a
row claims a CUDA measurement on a machine whose hardware record says `gpu: none`.
