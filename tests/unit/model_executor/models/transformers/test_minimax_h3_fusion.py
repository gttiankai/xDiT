import contextlib
import copy
from types import SimpleNamespace

import torch
import pytest

from xfuser.model_executor.models.transformers import transformer_minimax_h3 as h3


def _inputs():
    query = torch.randn(1, 3, 2, 128, dtype=torch.float32).to(torch.bfloat16)
    key = torch.randn(1, 3, 2, 128, dtype=torch.float32).to(torch.bfloat16)
    angles = torch.rand(3, 96) * 6
    attn = SimpleNamespace(
        norm_q=torch.nn.RMSNorm(128, eps=1e-5, dtype=torch.bfloat16),
        norm_k=torch.nn.RMSNorm(128, eps=1e-5, dtype=torch.bfloat16),
    )
    return attn, query, key, (angles.cos(), angles.sin())


def test_triton_qk_fusion_is_disabled_by_default(monkeypatch):
    processor = h3.xFuserMiniMaxH3AttnProcessor(use_ulysses_parallel_attention=False)
    attn, query, key, rope = _inputs()
    calls = []

    def unexpected(*args):
        calls.append(args)
        return args[0]

    monkeypatch.setattr(h3, "has_flydsl", lambda: False)
    monkeypatch.setattr(h3, "fused_qk_norm_rope", unexpected, raising=False)

    actual_q, actual_k = processor._norm_rope(attn, query, key, rope)

    assert processor.use_triton_fusion is False
    assert calls == []
    assert torch.equal(actual_q, h3._apply_rotary_emb(attn.norm_q(query), *rope))
    assert torch.equal(actual_k, h3._apply_rotary_emb(attn.norm_k(key), *rope))


def test_opted_in_processor_uses_triton_only_without_flydsl(monkeypatch):
    processor = h3.xFuserMiniMaxH3AttnProcessor(use_ulysses_parallel_attention=False)
    processor.use_triton_fusion = True
    attn, query, key, rope = _inputs()
    calls = []

    def fused(x, weight, cos, sin, eps):
        calls.append((x, weight, cos, sin, eps))
        return x + 1

    monkeypatch.setattr(h3, "has_flydsl", lambda: False)
    monkeypatch.setattr(h3, "fused_qk_norm_rope", fused, raising=False)

    actual_q, actual_k = processor._norm_rope(attn, query, key, rope)

    assert len(calls) == 2
    assert calls[0][1] is attn.norm_q.weight
    assert calls[1][1] is attn.norm_k.weight
    assert torch.equal(actual_q, query + 1)
    assert torch.equal(actual_k, key + 1)


def test_opted_in_processor_without_rope_keeps_plain_qk_norm(monkeypatch):
    processor = h3.xFuserMiniMaxH3AttnProcessor(use_ulysses_parallel_attention=False)
    processor.use_triton_fusion = True
    attn, query, key, _ = _inputs()

    def unexpected(*args):
        raise AssertionError("QKNormRoPE must not be called without rotary tables")

    monkeypatch.setattr(h3, "has_flydsl", lambda: False)
    monkeypatch.setattr(h3, "fused_qk_norm_rope", unexpected, raising=False)

    actual_q, actual_k = processor._norm_rope(attn, query, key, None)

    assert torch.equal(actual_q, attn.norm_q(query))
    assert torch.equal(actual_k, attn.norm_k(key))


def _tiny_config(layers=1):
    return {
        "num_attention_heads": 2,
        "attention_head_dim": 16,
        "hidden_size": 24,
        "num_layers": layers,
        "num_refiner_layers": 1,
        "ffn_dim": 32,
        "in_channels": 4,
        "audio_in_channels": 6,
        "patch_size": (1, 2, 2),
        "text_dim": 8,
        "freq_dim": 8,
        "time_embed_hidden_dim": 24,
        "time_embed_dim": 16,
        "rope_freq_dim": 2,
    }


def _tiny_model_inputs():
    text_tokens, audio_tokens, video_tokens = 4, 6, 8
    sequence = text_tokens + audio_tokens + video_tokens
    text_indices = torch.arange(text_tokens)
    audio_indices = torch.arange(text_tokens, text_tokens + audio_tokens)
    video_indices = torch.arange(text_tokens + audio_tokens, sequence)
    tags = torch.empty(sequence, dtype=torch.long)
    tags[text_indices] = 1
    tags[audio_indices] = 2
    tags[video_indices] = 0
    timesteps = torch.zeros(sequence, dtype=torch.long)
    timesteps[audio_indices] = 1
    positions = torch.zeros(sequence, 3)
    positions[:, 0] = torch.arange(sequence)
    generator = torch.Generator().manual_seed(42)
    return {
        "hidden_states": torch.randn(1, video_tokens, 16, generator=generator),
        "audio_hidden_states": torch.randn(1, audio_tokens, 6, generator=generator),
        "encoder_hidden_states": torch.randn(1, text_tokens, 8, generator=generator),
        "timestep": torch.tensor([0.7, 0.3]),
        "timestep_indices": timesteps,
        "token_tags": tags,
        "position_ids": positions,
        "video_indices": video_indices,
        "audio_indices": audio_indices,
        "text_indices": text_indices,
    }


def test_explicit_fusion_matches_the_complete_cpu_model_and_preserves_keys():
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel

    original = MiniMaxH3Transformer3DModel(**_tiny_config()).eval()
    fused = copy.deepcopy(original)
    original_keys = set(original.state_dict())

    h3.enable_minimax_h3_fusion(fused)
    h3.enable_minimax_h3_fusion(fused)

    assert set(fused.state_dict()) == original_keys
    with torch.no_grad():
        expected = original(**_tiny_model_inputs())
        actual = fused(**_tiny_model_inputs())
    assert torch.equal(actual.sample, expected.sample)
    assert torch.equal(actual.audio_sample, expected.audio_sample)


class _IdentityBranch(torch.nn.Module):
    def forward(self, hidden_states, *args):
        return hidden_states


class _FixedModulation(torch.nn.Module):
    def __init__(self, table):
        super().__init__()
        self.table = table

    def forward(self, temb):
        return self.table.chunk(6, dim=-1)


def test_fp32_modulation_is_applied_at_the_comfyui_bf16_use_point():
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel

    model = MiniMaxH3Transformer3DModel(**_tiny_config()).to(torch.bfloat16).eval()
    block = model.transformer_blocks[0]
    block.attn = _IdentityBranch()
    block.ff = _IdentityBranch()
    block.ff.net = torch.nn.ModuleList([torch.nn.Identity()])
    table = torch.randn(6, 6 * 24, dtype=torch.float32)
    block.adaln_proj = _FixedModulation(table)
    reference = copy.deepcopy(block)
    x = torch.randn(1, 7, 24, dtype=torch.float32).to(torch.bfloat16)
    indices = torch.tensor([0, 1, 2, 3, 4, 5, 0])
    temb = torch.empty(2, 16, dtype=torch.bfloat16)

    h3.enable_minimax_h3_fusion(model)

    def comfy_reference():
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = [
            value.to(torch.bfloat16) for value in table.chunk(6, dim=-1)
        ]
        value = reference.norm1(x)
        value = value * (1.0 + scale_msa.index_select(0, indices)) + shift_msa.index_select(0, indices)
        value = x + gate_msa.index_select(0, indices) * value
        residual = value
        value = reference.norm2(value)
        value = value * (1.0 + scale_mlp.index_select(0, indices)) + shift_mlp.index_select(0, indices)
        return residual + gate_mlp.index_select(0, indices) * value

    with torch.no_grad():
        old_result = reference(x, temb, indices, None)
        actual = model.transformer_blocks[0](x, temb, indices, None)
        expected = comfy_reference()

    assert old_result.dtype is torch.float32
    assert actual.dtype is torch.bfloat16
    assert torch.equal(actual, expected)


def test_only_the_ref2va_comfy_int8_loader_enables_fusion(monkeypatch):
    import accelerate
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
    from xfuser.model_executor.models.runner_models.minimax_h3 import xFuserMiniMaxH3Ref2VAModel

    transformer = MiniMaxH3Transformer3DModel(**_tiny_config()).eval()

    class FakeWrapper:
        @staticmethod
        def load_config(*args, **kwargs):
            return _tiny_config()

        def __new__(cls, **kwargs):
            return transformer

    monkeypatch.setattr(accelerate, "init_empty_weights", lambda: contextlib.nullcontext())
    monkeypatch.setattr("xfuser.comfy_quant.load_h3_dit_single_file_int8", lambda path, model, out_dtype: model)
    monkeypatch.delenv("XDIT_H3_COMFY_LORA", raising=False)
    model = object.__new__(xFuserMiniMaxH3Ref2VAModel)
    model.settings = SimpleNamespace(model_name="unused")

    actual = model._load_comfy_dit_int8("unused", None, FakeWrapper)

    assert actual is transformer
    assert isinstance(actual.transformer_blocks[0], h3._FusedMiniMaxH3TransformerBlock)
    assert isinstance(actual.token_refiner.refiner_blocks[0].ff.net[0], h3._FusedSwiGLU)


def test_dense_h3_and_non_h3_modules_keep_their_defaults():
    from diffusers.models.activations import SwiGLU
    from xfuser.core.attention.spec import AttentionBackendType

    dense = h3.xFuserMiniMaxH3Transformer3DWrapper(**_tiny_config(), attention_backend=AttentionBackendType.SDPA)
    unrelated_norm = torch.nn.RMSNorm(24)
    unrelated_swiglu = SwiGLU(24, 32)

    assert not isinstance(dense.transformer_blocks[0], h3._FusedMiniMaxH3TransformerBlock)
    assert dense.transformer_blocks[0].attn.processor.use_triton_fusion is False
    assert type(unrelated_norm) is torch.nn.RMSNorm
    assert type(unrelated_swiglu) is SwiGLU


def test_h3_image_construction_keeps_triton_fusion_disabled():
    pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3_image")
    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.model_executor.models.transformers.transformer_minimax_h3_image import (
        xFuserMiniMaxH3ImageTransformer2DWrapper,
    )

    config = _tiny_config()
    del config["audio_in_channels"]
    model = xFuserMiniMaxH3ImageTransformer2DWrapper(
        **config, num_pdd_heads=1, attention_backend=AttentionBackendType.SDPA
    )

    assert all(block.attn.processor.use_triton_fusion is False for block in model.transformer_blocks)
    assert not isinstance(model.transformer_blocks[0], h3._FusedMiniMaxH3TransformerBlock)


def test_vdn_construction_does_not_inherit_dense_fusion(monkeypatch):
    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.model_executor.models.transformers.vdn_minimax_h3 import transformer as vdn

    monkeypatch.setattr(vdn, "attach_vdn_modules", lambda *args, **kwargs: None)
    hybrid = {
        "softmax_attention": {"chunk": 0, "radius": 1},
        "linear_attention": {"linear_head_dim": 16, "short_conv": {"targets": []}},
    }
    model = vdn.xFuserMiniMaxH3VDNTransformer3DWrapper(
        **_tiny_config(), hybrid_attention=hybrid, attention_backend=AttentionBackendType.SDPA
    )

    assert not isinstance(model.transformer_blocks[0], h3._FusedMiniMaxH3TransformerBlock)
    assert model.transformer_blocks[0].attn.processor.use_triton_fusion is False
