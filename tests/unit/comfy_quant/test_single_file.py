"""ComfyUI 单文件量化与 LoRA 的数值回归测试。"""

import json
from types import SimpleNamespace

import pytest
import safetensors.torch
import torch
import torch.nn.functional as F

from xfuser.comfy_quant import int8_convrot
from xfuser.comfy_quant.single_file import (
    convert_h3_dit_state_dict_int8_runtime,
    load_h3_turbo_lora,
)


def test_swiglu_lora_bypass_follows_fc1_half_swap(monkeypatch, tmp_path):
    pytest.importorskip("comfy_kitchen")

    def fake_int8_linear(inputs, qdata, weight_scale, bias, out_dtype, convrot, convrot_groupsize):
        weight = qdata.float() * weight_scale.float()
        return F.linear(inputs.float(), weight, bias).to(out_dtype)

    # 只替换硬件量化 kernel；基础权重转换和 LoRA 旁路仍执行真实实现。
    monkeypatch.setattr(int8_convrot.ck, "int8_linear", fake_int8_linear)

    gate = torch.tensor([[1, 0], [0, 1]], dtype=torch.int8)
    hidden = torch.tensor([[2, 1], [1, 3]], dtype=torch.int8)
    raw_weight = torch.cat([gate, hidden], dim=0)
    metadata = json.dumps({"convrot": False, "convrot_groupsize": 256}).encode()
    _, modules = convert_h3_dit_state_dict_int8_runtime(
        {
            "blocks.0.mlp.fc1.weight": raw_weight,
            "blocks.0.mlp.fc1.weight_scale": torch.ones(4, 1),
            "blocks.0.mlp.fc1.comfy_quant": torch.tensor(list(metadata), dtype=torch.uint8),
        },
        out_dtype=torch.float32,
    )

    block = torch.nn.Module()
    block.ff = torch.nn.Module()
    block.ff.net = torch.nn.ModuleList([torch.nn.Module()])
    block.ff.net[0].proj = modules["transformer_blocks.0.ff.net.0.proj"]
    model = SimpleNamespace(transformer_blocks=torch.nn.ModuleList([block]))

    down = torch.tensor([[2.0, -1.0]])
    up = torch.tensor([[5.0], [7.0], [11.0], [13.0]])
    lora_path = tmp_path / "turbo.safetensors"
    safetensors.torch.save_file(
        {
            "diffusion_model.blocks.0.mlp.fc1.lora_A.weight": down,
            "diffusion_model.blocks.0.mlp.fc1.lora_B.weight": up,
            "diffusion_model.blocks.0.mlp.fc1.alpha": torch.tensor(2.0),
        },
        lora_path,
    )
    assert load_h3_turbo_lora(lora_path, model, strength=0.75, out_dtype=torch.float32) == 1

    inputs = torch.tensor([[3.0, -2.0]])
    swapped_weight = torch.cat([hidden, gate], dim=0).float()
    swapped_up = torch.cat([up[2:], up[:2]], dim=0)
    expected = F.linear(inputs, swapped_weight)
    expected = expected + 1.5 * (inputs @ down.t()) @ swapped_up.t()

    actual = block.ff.net[0].proj(inputs)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        actual[..., :2] * F.silu(actual[..., 2:]),
        expected[..., :2] * F.silu(expected[..., 2:]),
    )
