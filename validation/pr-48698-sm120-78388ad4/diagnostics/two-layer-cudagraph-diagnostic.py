#!/usr/bin/env python3
"""Two-layer shared-wrapper eager and CUDA-graph contamination diagnostic."""

from __future__ import annotations

import json
from dataclasses import dataclass
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from flashinfer.fp4_quantization import fp4_quantize

from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
    nvfp4_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.flashinfer_b12x_moe import (
    FlashInferB12xExperts,
)
from vllm.model_executor.layers.quantization.utils.flashinfer_fp4_moe import (
    reorder_w1w3_to_w3w1,
)
from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager


M, N, K, E, TOPK = 16, 128, 256, 8, 2
DTYPE = torch.bfloat16


@dataclass
class LayerData:
    experts: FlashInferB12xExperts
    w1_q: torch.Tensor
    w2_q: torch.Tensor
    w1_ref: torch.Tensor
    w2_ref: torch.Tensor
    output: torch.Tensor


def make_layer(seed: int) -> LayerData:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    w1_ref = torch.randn(
        (E, 2 * N, K), device="cuda", dtype=DTYPE, generator=generator
    ) / 15
    w2_ref = torch.randn(
        (E, K, N), device="cuda", dtype=DTYPE, generator=generator
    ) / 15
    global_scale = torch.ones(1, device="cuda", dtype=torch.float32)
    dummy_scale = torch.ones((E, 2 * N, 1), device="cuda", dtype=torch.float32)
    w1_reordered, _ = reorder_w1w3_to_w3w1(w1_ref.clone(), dummy_scale)
    w1_q_flat, w1_sf_flat = fp4_quantize(
        w1_reordered.reshape(E * 2 * N, K),
        global_scale=global_scale,
        sf_vec_size=16,
        is_sf_swizzled_layout=True,
    )
    w2_q_flat, w2_sf_flat = fp4_quantize(
        w2_ref.reshape(E * K, N),
        global_scale=global_scale,
        sf_vec_size=16,
        is_sf_swizzled_layout=True,
    )
    w1_q = w1_q_flat.view(E, 2 * N, K // 2)
    w2_q = w2_q_flat.view(E, K, N // 2)
    w1_scale = w1_sf_flat.view(E, 2 * N, w1_sf_flat.shape[1])
    w2_scale = w2_sf_flat.view(E, K, w2_sf_flat.shape[1])
    ones = torch.ones(E, device="cuda", dtype=torch.float32)
    quant_config = nvfp4_moe_quant_config(
        g1_alphas=ones.clone(),
        g2_alphas=ones.clone(),
        a1_gscale=ones.clone(),
        a2_gscale=ones.clone(),
        w1_scale=w1_scale,
        w2_scale=w2_scale,
    )
    moe_config = FusedMoEConfig(
        num_experts=E,
        experts_per_token=TOPK,
        hidden_dim=K,
        intermediate_size=N,
        num_local_experts=E,
        num_logical_experts=E,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=DTYPE,
        device="cuda",
        routing_method=RoutingMethodType.TopK,
        max_num_tokens=64,
    )
    experts = FlashInferB12xExperts(moe_config, quant_config)
    layer = SimpleNamespace(
        w13_weight=w1_q,
        w2_weight=w2_q,
        w13_weight_scale=w1_scale,
        w13_weight_scale_2=quant_config.g1_alphas,
        w2_weight_scale=w2_scale,
        w2_weight_scale_2=quant_config.g2_alphas,
    )
    experts.process_weights_after_loading(layer)
    return LayerData(
        experts=experts,
        w1_q=w1_q,
        w2_q=w2_q,
        w1_ref=w1_ref,
        w2_ref=w2_ref,
        output=torch.empty((M, K), device="cuda", dtype=DTYPE),
    )


def apply(layer: LayerData, x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor):
    layer.experts.apply(
        output=layer.output,
        hidden_states=x,
        w1=layer.w1_q,
        w2=layer.w2_q,
        topk_weights=weights,
        topk_ids=ids,
        activation=MoEActivation.SILU,
        global_num_experts=E,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=None,
        workspace2=None,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )


def reference(
    layer: LayerData, x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor
) -> torch.Tensor:
    output = torch.zeros_like(x)
    for token in range(M):
        for route in range(TOPK):
            expert = int(ids[token, route])
            projected = x[token].float() @ layer.w1_ref[expert].float().T
            gate, up = projected.chunk(2)
            activated = F.silu(gate) * up
            down = activated @ layer.w2_ref[expert].float().T
            output[token] += (weights[token, route].float() * down).to(DTYPE)
    return output


def check(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float | bool]:
    delta = (actual.float() - expected.float()).abs()
    passed = torch.allclose(actual, expected, atol=0.2, rtol=0.2)
    return {
        "passed_atol_0.2_rtol_0.2": bool(passed),
        "maximum_absolute_error": float(delta.max()),
        "mean_absolute_error": float(delta.mean()),
    }


torch.manual_seed(991)
torch.cuda.manual_seed_all(991)
init_workspace_manager(torch.device("cuda:0"))
try:
    owner = VllmConfig(
        parallel_config=ParallelConfig(pipeline_parallel_size=1)
    )
    with set_current_vllm_config(owner):
        first = make_layer(11)
        second = make_layer(29)

    x = torch.randn((M, K), device="cuda", dtype=DTYPE) / 10
    ids = torch.randint(0, E, (M, TOPK), device="cuda", dtype=torch.int32)
    weights = torch.rand((M, TOPK), device="cuda", dtype=torch.float32)
    weights /= weights.sum(dim=1, keepdim=True)
    ref_first = reference(first, x, weights, ids)
    ref_second = reference(second, x, weights, ids)

    results: dict[str, object] = {
        "same_wrapper": first.experts._wrapper is second.experts._wrapper,
        "distinct_w1_storage": first.w1_q.data_ptr() != second.w1_q.data_ptr(),
        "distinct_reference_max_abs": float(
            (ref_first.float() - ref_second.float()).abs().max()
        ),
        "eager": [],
        "graph_replay": [],
    }

    # A-B-A proves the pointer-keyed view cache is invalidated between layers.
    for label, layer, expected in (
        ("A", first, ref_first),
        ("B", second, ref_second),
        ("A-after-B", first, ref_first),
    ):
        apply(layer, x, weights, ids)
        torch.cuda.synchronize()
        results["eager"].append({"label": label, **check(layer.output, expected)})

    # Warm all allocations before capture, then capture each layer through the
    # same mutable FlashInfer wrapper and replay in alternating order.
    warmup_stream = torch.cuda.Stream()
    with torch.cuda.stream(warmup_stream):
        apply(first, x, weights, ids)
        apply(second, x, weights, ids)
    torch.cuda.current_stream().wait_stream(warmup_stream)
    torch.cuda.synchronize()

    pool = torch.cuda.graph_pool_handle()
    graph_first = torch.cuda.CUDAGraph()
    graph_second = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_first, pool=pool):
        apply(first, x, weights, ids)
    with torch.cuda.graph(graph_second, pool=pool):
        apply(second, x, weights, ids)

    for label, graph, layer, expected in (
        ("A", graph_first, first, ref_first),
        ("B", graph_second, second, ref_second),
        ("B-repeat", graph_second, second, ref_second),
        ("A-after-B", graph_first, first, ref_first),
        ("B-after-A", graph_second, second, ref_second),
        ("A-final", graph_first, first, ref_first),
    ):
        graph.replay()
        torch.cuda.synchronize()
        results["graph_replay"].append(
            {"label": label, **check(layer.output, expected)}
        )

    results["all_passed"] = all(
        item["passed_atol_0.2_rtol_0.2"]
        for section in ("eager", "graph_replay")
        for item in results[section]
    )
    print(json.dumps(results, indent=2))
finally:
    reset_workspace_manager()
