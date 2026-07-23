# Matched shared B12x versus FlashInfer CUTLASS

This comparison describes only matched single-stream, batch-one decode
throughput and matched capacity. It is not a general serving-throughput
benchmark.

## Configuration invariants

Both arms used:

- exact vLLM head `78388ad4ace221ad5275ee5225f7cc68cc968e00`;
- FlashInfer 0.6.14 and PyTorch 2.11.0+cu130;
- the same Unsloth snapshot and compressed-tensors loader;
- TP=2, DP=1, FP8 KV cache, and 0.92 GPU-memory utilization;
- 262,144 maximum model length, 3 maximum sequences, and 8,192 batched tokens;
- chunked prefill, asynchronous scheduling, and prefix caching;
- FlashInfer attention and automatic FlashInfer CUTLASS NVFP4 linear GEMM;
- qwen3 reasoning and qwen3_coder tool-call parsers;
- full plus piecewise CUDA graphs;
- the same prompt, medium reasoning, streaming, exactly 1,024 generated
  tokens, one warmup, ten trials, one request in flight, and no preemptions.

The only intentional server difference was
`--moe-backend flashinfer_b12x` versus `--moe-backend auto`; the latter
resolved to `FLASHINFER_CUTLASS`.

## Results

| Metric | Shared B12x | FlashInfer CUTLASS |
| --- | ---: | ---: |
| Mean decode tok/s | 182.4556 | 163.5702 |
| Median tok/s | 182.4215 | 163.4756 |
| Minimum / maximum tok/s | 182.3210 / 182.6545 | 163.4045 / 163.7882 |
| Sample SD | 0.1356 | 0.1531 |
| CV | 0.0743% | 0.0936% |
| Mean TTFT | 0.09653 s | 0.09661 s |
| Request peak GPU 0 / 1 | 14,821.0 / 14,859.375 MiB | 14,741.0 / 14,775.375 MiB |
| KV cache | 2.44 GiB | 2.34 GiB |
| KV tokens | 484,569 | 464,709 |
| Graph pool | 0.45 GiB | 0.46 GiB |
| Clean-cache engine initialization | 315.95 s | 657.02 s |

The arithmetic is:

```text
(182.4556439 / 163.5701952 - 1) * 100 = 11.5452% -> 11.55%
```

Shared B12x restored 19,860 KV tokens over matched CUTLASS (+4.27%) while
using roughly 80–84 MiB more at request steady state. Its lower profile
activation still yielded more KV capacity.

CUTLASS's clean-cache startup included first-use FlashInfer compilation and
had a higher transient peak (15,797.0 / 15,831.375 MiB). That transient is not
its request steady state.

## API parity

The corrected functional matrix found no backend difference:

- ordinary JSON/SSE: 2/2 per backend;
- forced calls: 2/2 per backend;
- automatic calls: 6/6 per backend;
- automatic-selection misses: zero;
- tool/parser/worker/CUDA/NCCL failures: zero.

Factory reasoning exhausted 16,384 tokens in both transports and both arms,
then completed at the permitted 32,768 retry in both transports and both arms.
One stochastic B12x streaming answer had inconsistent clock arithmetic; its
protocol was valid, and this single answer-quality sample does not establish a
backend-dependent defect.

Cross-version historical results are not used as backend-only evidence.
