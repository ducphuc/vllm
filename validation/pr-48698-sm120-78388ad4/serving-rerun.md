# Corrected serving validation with valid output budgets

## Why the old 192-token result was inconclusive

The earlier current-head weather request set `max_output_tokens=192`, omitted
the intended `reasoning.effort="none"`, and used `tool_choice="required"`.
Both shared B12x and matched CUTLASS returned valid HTTP 200 Responses API JSON
with `status="incomplete"` and
`incomplete_details.reason="max_output_tokens"` while the model was still
emitting planning text. The output ended inside city-argument JSON before a
complete function-call item could reach the parser.

That result excluded B12x-specific causation but did not test successful tool
plumbing. It was neither a parser failure nor a model refusal.

## Corrected budgets and separation of claims

- Exact output: effort none, 1,024 tokens, JSON and SSE.
- Forced `get_weather`: effort none, explicit function choice, 4,096 tokens,
  JSON and SSE.
- Automatic `get_weather`: effort low, tool choice auto, 8,192 tokens, three
  JSON and three SSE repetitions per backend.
- Bounded reasoning: effort medium, 16,384 tokens, then one permitted retry at
  32,768 because the first attempt exhausted its budget.

Each backend ran in its own clean server process with the same model,
dependencies, TP size, cache dtype, attention/linear backends, parsers, chat
template, CUDA-graph mode, and serving limits. Only the MoE backend differed.

## Results

| Test | Shared B12x | FlashInfer CUTLASS |
| --- | ---: | ---: |
| Exact JSON/SSE | 2/2 | 2/2 |
| Forced function JSON/SSE | 2/2 | 2/2 |
| Automatic function JSON/SSE | 6/6 | 6/6 |
| Automatic selection misses | 0 | 0 |
| Parser errors | 0 | 0 |
| Reasoning at 16,384 | 2/2 token-limited | 2/2 token-limited |
| Reasoning retry at 32,768 | 2/2 completed | 2/2 completed |

All four forced calls emitted exactly `get_weather` with valid
`{"location":"Phoenix, Arizona"}` arguments. All twelve automatic-selection
requests chose the same function with valid Phoenix arguments. All corrected
streaming calls had ordered events, one terminal `response.completed`, valid
arguments, and no duplicates or parser errors.

A normal reasoning response reached a final answer at 32,768 on both
transports and both backends. All four completed answers addressed continuous
and whole-batch interpretations. One B12x streaming sample contained
contradictory clock arithmetic; its JSON/SSE, reasoning parser, final-message
item, and worker state were valid. This is an answer-quality observation under
default-temperature sampling, not an infrastructure or parser failure.

## Corrected review classification

Remove the prior tool-call defect claim. The exact replacement is:

> **Tool-call validation — PASS after correcting the request budget and
> reasoning configuration.** The earlier 192-token request was inconclusive:
> it omitted the intended `reasoning.effort="none"` and both B12x and CUTLASS
> exhausted the budget while emitting visible planning text before a function
> call could be serialized. In the corrected matched rerun, forced
> `get_weather` calls completed in both JSON and SSE modes on both backends
> with valid Phoenix, Arizona arguments. Automatic tool choice also completed
> successfully in all three JSON and all three SSE repetitions per backend at
> an 8,192-token ceiling. No tool-parser, Responses API, worker, CUDA, or NCCL
> defect was reproduced. The original result should be classified only as
> **INCONCLUSIVE — output budget exhausted**, not as a verified defect.

This small request matrix is functional validation, not a throughput
benchmark.
