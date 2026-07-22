# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts import flashinfer_b12x_moe
from vllm.model_executor.layers.fused_moe.experts.flashinfer_b12x_moe import (
    FlashInferB12xExperts,
)


@pytest.fixture
def experts() -> FlashInferB12xExperts:
    instance = object.__new__(FlashInferB12xExperts)
    instance.quant_config = SimpleNamespace(
        w1_scale=torch.empty(1),
        w2_scale=torch.empty(1),
        g1_alphas=torch.rand(4),
        g2_alphas=torch.rand(4),
    )
    instance._fc2_input_scale = torch.rand(4)
    instance.w1_sf_mma = torch.rand(4, 2)
    instance.w2_sf_mma = torch.rand(4, 2)
    instance.num_local_experts = 4
    instance.out_dtype = torch.bfloat16
    instance._wrapper = None
    return instance


def _apply(
    experts: FlashInferB12xExperts, activation: MoEActivation
) -> dict[str, torch.Tensor]:
    tensors = {
        "output": torch.empty(3, 8),
        "hidden_states": torch.rand(3, 8),
        "w1": torch.rand(4, 16, 4),
        "w2": torch.rand(4, 8, 8),
        "topk_weights": torch.rand(3, 2),
        "topk_ids": torch.tensor([[0, 1], [2, 3], [1, 2]], dtype=torch.int64),
    }
    experts.apply(
        **tensors,
        activation=activation,
        global_num_experts=8,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=None,
        workspace2=None,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )
    return tensors


def test_silu_uses_stateless_function(monkeypatch, experts):
    fused_moe = Mock()
    ensure_wrapper = Mock()
    monkeypatch.setattr(flashinfer_b12x_moe, "flashinfer_b12x_fused_moe", fused_moe)
    monkeypatch.setattr(experts, "_ensure_wrapper", ensure_wrapper)

    tensors = _apply(experts, MoEActivation.SILU)

    ensure_wrapper.assert_not_called()
    fused_moe.assert_called_once()
    kwargs = dict(fused_moe.call_args.kwargs)
    torch.testing.assert_close(
        kwargs.pop("token_selected_experts"), tensors["topk_ids"].to(torch.int32)
    )
    tensor_args = {
        "x": tensors["hidden_states"],
        "token_final_scales": tensors["topk_weights"],
        "w1_weight": tensors["w1"],
        "w1_weight_sf": experts.w1_sf_mma,
        "w1_alpha": experts.g1_alphas,
        "fc2_input_scale": experts._fc2_input_scale,
        "w2_weight": tensors["w2"],
        "w2_weight_sf": experts.w2_sf_mma,
        "w2_alpha": experts.g2_alphas,
        "output": tensors["output"],
    }
    for name, expected in tensor_args.items():
        assert kwargs.pop(name) is expected
    assert kwargs == {
        "num_experts": 8,
        "top_k": 2,
        "num_local_experts": 4,
        "output_dtype": torch.bfloat16,
    }


def test_relu2_uses_wrapper(monkeypatch, experts):
    fused_moe = Mock()
    wrapper = Mock()
    wrapper.run.return_value = torch.rand(3, 8)

    def ensure_wrapper():
        experts._wrapper = wrapper

    monkeypatch.setattr(flashinfer_b12x_moe, "flashinfer_b12x_fused_moe", fused_moe)
    monkeypatch.setattr(experts, "_ensure_wrapper", ensure_wrapper)

    tensors = _apply(experts, MoEActivation.RELU2_NO_MUL)

    fused_moe.assert_not_called()
    wrapper.run.assert_called_once()
    torch.testing.assert_close(tensors["output"], wrapper.run.return_value)
