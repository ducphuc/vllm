# Independent SM120 validation evidence for vLLM PR #48698

This directory is a compact, public reproducibility bundle for an independent
validation of vLLM PR #48698.

- Exact tested base: `1a659a0c370942bae3c8567902e38bddbbae95f3`
- Exact tested head: `78388ad4ace221ad5275ee5225f7cc68cc968e00`
- Runtime scope: two RTX 5060 Ti 16 GiB GPUs, CUDA 13, TP=2, DP=1

DP1 shared-wrapper ownership and eager-allocation lifecycle passed on
real CUDA-13 SM120 hardware. DP2 capacity construction is
source-grounded and covered by CPU contract tests in the PR, but real
DP2 runtime behavior was not tested here.

The tested model requires approximately 30 GiB per complete replica.
The host has two 16 GiB GPUs and can run TP=2/DP=1 by sharding the
model, but cannot run TP=1/DP=2 because each DP rank would require a
full replica on one 16 GiB GPU.

## Top-level result

The exact base reproduced the per-layer FlashInfer B12x workspace OOM during
its first profiling inference. With only the PR diff changed, the exact head
started the matched Unsloth Qwen3.6 NVFP4 model, retained B12x and NCCL
P2P/CUMEM, captured and replayed full and piecewise CUDA graphs, exposed
484,569 KV tokens, and remained stable across 145 exact-output requests.

The focused two-layer diagnostic found no cross-layer weight or workspace
contamination. The full 48-case SM120 numerical matrix passed. Corrected
serving tests found no tool-parser or backend defect. A narrow matched
single-stream, batch-one benchmark measured 182.456 tok/s for shared B12x and
163.570 tok/s for FlashInfer CUTLASS.

This report does not determine overall PR readiness.

## Evidence map

- `environment.txt`: sanitized host and software inventory
- `commands.sh`: sanitized reproduction-reference commands
- `result.md`: main hardware-validation findings and limits
- `comparison.md`: matched B12x versus CUTLASS results
- `serving-rerun.md`: corrected output-budget and tool-call results
- `test-matrix.tsv`: machine-readable validation matrix
- `benchmark-summary.tsv`: machine-readable narrow benchmark summary
- `evidence-manifest.tsv`: source records, source hashes, and transformations
- `diagnostics/`: standalone two-layer graph diagnostic and exact output
- `log-excerpts/`: narrowly scoped, sanitized primary evidence
- `checksums.sha256`: deterministic hashes of this public bundle

## Reproduction limits

The commands are a reference transcript, not a portable installer. Reproducing
the results requires the exact model snapshots, compatible CUDA-13 SM120
hardware, the recorded vLLM wheel/dependencies, and sufficient aggregate GPU
memory. No real DP2 run was attempted. The NVIDIA ModelOpt result is startup
and memory validation only; its W4A16 numerical correctness was not
established.

No model weights, caches, credentials, private data, hostnames, usernames, or
private network addresses are included.
