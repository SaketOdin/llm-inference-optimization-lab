# ADR 0004: Cost model assumptions

## Status
Accepted

## Context
"Self-hosting is cheaper than the API" depends on throughput, utilisation and price, and those are
easy to fake. The cost model must never present an assumption as a measurement.

## Decision
- Formula: `$ / 1M tokens = hourly_usd / (tokens_per_sec x 3600 x utilization) x 1e6`.
- Hardware profiles (`configs/hardware_profiles.yaml`) are either:
  - `measured`: throughput comes from a benchmark report run **on that hardware**; or
  - `assumed`: the user types throughput (`assumed_tps`); rows are labelled `assumed`.
- Simulated batching throughput is **never** fed into cost rows; only measured rows are.
- API pricing is a parameterised calculator (`configs/api_pricing.yaml`) with placeholder tiers,
  blended as `output_price + (input tokens per output token) x input_price`. We do not call or measure
  any API.
- All prices in the repo are placeholders and labelled as such.

## Consequences
- Utilisation dominates real cost: a server busy 10% of the time costs 10x more per token than
  the headline number. The default laptop profile assumes 50%.
- The model ignores engineering time, power, networking, redundancy (at least 2 replicas) and
  quality differences between a 0.5B model and an API model, which usually decide the question.
