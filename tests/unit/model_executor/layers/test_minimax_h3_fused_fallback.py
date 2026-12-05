import pytest
import torch
import torch.nn.functional as F

from xfuser.model_executor.layers.minimax_h3_fused import (
    fused_rms_norm,
    fused_swiglu_proj,
    indexed_gate_add_,
    indexed_scale_shift_,
)


def _scale_shift(x, shift, scale, indices):
    return x * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)


def _gate_add(x, gate, other, indices):
    return x + gate.index_select(0, indices) * other


def test_indexed_operations_match_eager_on_cpu_without_mutating_inputs():
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(2, 7, 32, generator=generator, dtype=torch.float32).to(torch.bfloat16)
    other = torch.randn(x.shape, generator=generator, dtype=torch.float32).to(torch.bfloat16)
    table = torch.randn(6, 6 * 32, generator=generator, dtype=torch.float32).to(torch.bfloat16)
    shift, scale, gate = table.chunk(6, dim=-1)[:3]
    indices = torch.tensor([0, 5, 1, 0, 3, 2, 4])
    original_x = x.clone()

    scaled = indexed_scale_shift_(x, shift, scale, indices)
    assert torch.equal(scaled, _scale_shift(original_x, shift, scale, indices))
    assert torch.equal(x, original_x)

    gated = indexed_gate_add_(x, gate, other, indices)
    assert torch.equal(gated, _gate_add(original_x, gate, other, indices))
    assert torch.equal(x, original_x)


def test_indexed_operations_preserve_autograd_and_input_storage():
    x = torch.randn(4, 16, requires_grad=True)
    other = torch.randn(4, 16)
    shift = torch.randn(3, 16)
    scale = torch.randn(3, 16)
    gate = torch.randn(3, 16)
    indices = torch.tensor([0, 1, 2, 1])
    original_x = x.detach().clone()

    scaled = indexed_scale_shift_(x, shift, scale, indices)
    gated = indexed_gate_add_(x, gate, other, indices)

    assert torch.equal(scaled, _scale_shift(x, shift, scale, indices))
    assert torch.equal(gated, _gate_add(x, gate, other, indices))
    assert torch.equal(x.detach(), original_x)
    assert scaled.grad_fn is not None
    assert gated.grad_fn is not None


def test_empty_indexed_operations_keep_their_shape():
    x = torch.empty(1, 0, 32, dtype=torch.bfloat16)
    table = torch.empty(3, 32, dtype=torch.bfloat16)
    indices = torch.empty(0, dtype=torch.long)

    assert indexed_scale_shift_(x, table, table, indices).shape == x.shape
    assert indexed_gate_add_(x, table, x, indices).shape == x.shape


def test_rms_norm_cpu_matches_the_native_module():
    x = torch.randn(2, 5, 32)
    weight = torch.randn(32)

    actual = fused_rms_norm(x, weight, 1e-5)
    expected = F.rms_norm(x, (32,), weight, 1e-5)

    assert torch.equal(actual, expected)


def test_packed_swiglu_cpu_and_non_contiguous_inputs_match_diffusers_order():
    x = torch.randn(2, 3, 64, dtype=torch.float32).to(torch.bfloat16)
    up, gate = x.chunk(2, dim=-1)
    expected = up * F.silu(gate)

    assert torch.equal(fused_swiglu_proj(x), expected)
    assert torch.equal(fused_swiglu_proj(x.transpose(0, 1)), expected.transpose(0, 1))


def test_packed_swiglu_rejects_an_odd_trailing_width():
    with pytest.raises(ValueError, match="even"):
        fused_swiglu_proj(torch.empty(2, 31))
