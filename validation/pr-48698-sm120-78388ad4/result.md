# CUDA-13 SM120 validation result

## Scope

This report applies only to:

- base `1a659a0c370942bae3c8567902e38bddbbae95f3`;
- head `78388ad4ace221ad5275ee5225f7cc68cc968e00`;
- two RTX 5060 Ti 16 GiB GPUs (SM120);
- TP=2 and DP=1;
- FlashInfer 0.6.14 with PyTorch 2.11.0+cu130.

The primary checkpoint was Unsloth
`Qwen3.6-35B-A3B-NVFP4-Fast`, snapshot
`1c3f884bc99aac2524f6d49bcbac8c88401afd66`.

## Base control and exact-head startup

The exact base failed during the first profiling inference while constructing
per-layer `B12xMoEWrapper` storage. The two TP ranks concurrently failed in
FlashInfer static-workspace allocation: one at a 20 MiB
`packed_input_scale` allocation with 14 MiB free and the other at a 160 MiB
`packed_input` allocation. The engine did not reach KV-cache allocation or
health.

With only the PR diff changed, the exact head became healthy at the same
serving parameters:

- `FLASHINFER_B12X` remained selected;
- both TP ranks initialized and NCCL used P2P/CUMEM;
- FlashInfer attention and the automatic FlashInfer CUTLASS NVFP4 linear
  kernel remained selected;
- model loading reported 10.31 GiB in 20.38 seconds;
- the first profile completed;
- KV capacity was 484,569 tokens / 2.44 GiB;
- full and piecewise CUDA graphs captured; graph-pool use was 0.45 GiB;
- steady/request memory was 14,821.0 / 14,857.375 MiB;
- observed request peak was 14,821.0 / 14,859.375 MiB.

The bounded startup trace, source-visible registry, ownership tests, and
absence of the base's repeated lazy-allocation climb are jointly consistent
with one compatible shared wrapper per live owner and rank.

## Ownership, graph, and numerical validation

### DP1 shared-wrapper ownership: PASS

The PR's four CPU contract tests passed. They cover same-owner sharing for
SiLU and ReLU2, DP-scaled capacity construction, call-argument forwarding,
caller-output copy, final-owner release, and isolation between live owners.

The standalone two-layer diagnostic created compatible layers under one owner
with distinct FP4 weights and scales. Both layers shared the same wrapper.
Eager order `A -> B -> A` and captured replay order
`A -> B -> B -> A -> B -> A` matched separate BF16 references at
`atol=0.2, rtol=0.2`. Maximum absolute errors remained 0.009888 for A and
0.010681 for B. No stale output, graph corruption, or cross-layer weight
contamination was observed.

The complete existing SM120 file passed all 48 cases: 24 SiLU and 24 ReLU2
cases across 8/16 experts, top-k 1/2/4, and four token/hidden/intermediate
geometries, each compared with an eager BF16 `torch_moe` reference.

The server captured piecewise shapes 1/2/4 and full decode shapes 1/2.
Alternating request widths `1 -> 3 -> 1 -> 2 -> 1 -> 3` produced 11/11
completed exact outputs.

## API, stability, and lifecycle

The corrected serving matrix passed ordinary JSON/SSE completion, forced tool
calls, and automatic tool selection on both B12x and matched CUTLASS:

- forced tool calls: 4/4;
- automatic tool calls: 12/12, zero selection misses;
- parser, worker, CUDA, and NCCL errors: zero.

The earlier 192-token weather request was output-budget exhaustion, not a
verified defect. See `serving-rerun.md`.

Five warmups, 100 sequential requests, and 20 pairs of concurrent requests
completed: 145/145 exact outputs, zero failures, and zero preemptions. Every
ten-request GPU checkpoint remained 14,821.0 / 14,857.375 MiB. Server-tree
RSS changed by 0.211 MiB across the exact soak.

### Eager-allocation CUMEM lifecycle: PASS

Clean shutdown, fresh-process restart, and two supported level-1 CUMEM
sleep/wake cycles succeeded. Sleep freed approximately 12.78/12.81 GiB on the
two ranks, wake restored weights and KV cache, and a temperature-zero response
matched before and after the second cycle. No stale-pointer, graph-replay, or
workspace-lifetime failure was observed.

## Matched performance

This is only matched single-stream, batch-one decode throughput. Each backend
used one warmup and ten measured streaming trials with exactly 1,024 generated
tokens, one request in flight, and zero preemptions.

- shared B12x: 182.456 tok/s mean, 0.09653 s mean TTFT;
- FlashInfer CUTLASS: 163.570 tok/s mean, 0.09661 s mean TTFT;
- relative decode difference: +11.55%.

There was no measured decode penalty from invalidating FlashInfer weight views
as execution advanced through layers.

## Additional ModelOpt checkpoint

The NVIDIA ModelOpt W4A16 checkpoint started, retained B12x, avoided the
per-layer workspace failure, captured graphs, and exposed 504,428 KV tokens.

### ModelOpt W4A16 numerical correctness: NOT ESTABLISHED

The tested call site did not propagate the required
`quant_mode="w4a16"` / `source_format="modelopt"` semantics, and no accepted
deterministic reference was available. This result is startup and memory
validation only.

## Required classifications and limits

- **DP1 shared-wrapper ownership: PASS**
- **Eager-allocation CUMEM lifecycle: PASS**
- **DP2 capacity source/contract: COVERED BY PR SOURCE AND CPU CONTRACT TESTS**
- **Real DP2 runtime: NOT TESTED — HARDWARE CAPACITY LIMIT**
- **ModelOpt W4A16 numerical correctness: NOT ESTABLISHED**
- **Overall PR readiness: NOT DETERMINED BY THIS VALIDATION**

The tested model requires approximately 30 GiB per complete replica. TP=2/DP=1
fits by sharding it across both 16 GiB GPUs. TP=1/DP=2 would require one full
replica on each 16 GiB GPU and cannot run on this host. CPU offload was not
used as a substitute.

Non-BF16 configurations, real DP2 communication/graph behavior, and ModelOpt
numerical equivalence are outside this hardware-validation result.
