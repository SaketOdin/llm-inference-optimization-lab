# ADR 0003: Why speculative decoding may not help on CPU

## Status
Accepted

## Context
Speculative decoding drafts k tokens with a cheap proposer and verifies them with one target forward
pass. On a GPU, decode is memory-bandwidth bound and the target forward for k+1 positions costs about
the same as for 1, so accepted drafts are nearly free. On a CPU the situation is different:

1. CPU decode for a small model is closer to compute bound; verifying k positions costs noticeably
   more than one.
2. The draft model competes for the same cores as the target; there is no idle hardware.
3. For small targets (360M) the draft/target cost ratio is poor (135M is ~1/3 of the target, not 1/20).
4. Assisted generation in transformers is batch-size-1 only.

## Decision
- Measure both proposers honestly on CPU: a **draft model** (`assistant_model`, same tokenizer family:
  SmolLM2-135M drafting for SmolLM2-360M) and **prompt-lookup decoding** (n-gram drafts copied from the
  prompt; no extra model).
- Use two prompt types: open-ended (little overlap with the prompt) and input-grounded (the answer
  copies spans of the input).
- Report acceptance rate (accepted / proposed draft tokens, recorded by wrapping transformers'
  candidate generators), accepted tokens per verify step, speedup vs the same target without
  speculation, and whether greedy output is identical to the baseline.
- A speedup below 1.0 is a result, not a bug, and is published as such.

## Consequences
- Expect prompt lookup to help on grounded prompts (extraction, rewriting, RAG answers) and not on
  open-ended ones, and draft models to help little on CPU.
- Greedy speculative decoding is lossless in exact arithmetic; tiny numeric differences in batched
  verification can occasionally flip a token, so `output_match_rate` is a gate *warning*, not a failure.
- On GPU, use vLLM's `speculative_config` (adapter config in `configs/suites/gpu.yaml`); not run here.
