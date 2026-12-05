import pytest
import torch
import torch.nn.functional as F

from xfuser.model_executor.layers import minimax_h3_fused as fused
from xfuser.model_executor.layers.minimax_h3_fused import (
    fused_rms_norm,
    fused_qk_norm_rope,
    fused_swiglu_proj,
    indexed_gate_add_,
    indexed_scale_shift_,
)

pytestmark = pytest.mark.nvidia

if not torch.cuda.is_available() or not fused.TRITON_AVAILABLE:
    pytest.skip("requires NVIDIA CUDA and Triton", allow_module_level=True)


@pytest.fixture(autouse=True)
def inference_mode():
    with torch.no_grad():
        yield


def _scale_shift(x, shift, scale, indices):
    return x * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)


def _gate_add(x, gate, other, indices):
    return x + gate.index_select(0, indices) * other


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("hidden", [1024, 5376])
def test_indexed_scale_shift_is_bit_exact_for_h3_strided_tables(index_dtype, hidden):
    generator = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn(1, 257, hidden, device="cuda", dtype=torch.bfloat16, generator=generator)
    table = torch.randn(9, 6 * hidden, device="cuda", dtype=torch.bfloat16, generator=generator)
    shift, scale = table.chunk(6, dim=-1)[:2]
    indices = torch.randint(0, 9, (257,), device="cuda", dtype=index_dtype, generator=generator)
    expected = _scale_shift(x, shift, scale, indices)

    actual = indexed_scale_shift_(x, shift, scale, indices)

    assert torch.equal(actual, expected)
    assert actual.data_ptr() == x.data_ptr()
    assert torch.equal(x, expected)


@pytest.mark.parametrize("hidden", [1024, 5376])
def test_indexed_gate_add_is_bit_exact_for_h3_activations(hidden):
    generator = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn(1, 513, hidden, device="cuda", dtype=torch.bfloat16, generator=generator)
    other = torch.randn(x.shape, device="cuda", dtype=torch.bfloat16, generator=generator)
    table = torch.randn(9, 6 * hidden, device="cuda", dtype=torch.bfloat16, generator=generator)
    gate = table.chunk(6, dim=-1)[2]
    indices = torch.randint(0, 9, (513,), device="cuda", generator=generator)
    expected = _gate_add(x, gate, other, indices)

    actual = indexed_gate_add_(x, gate, other, indices)

    assert torch.equal(actual, expected)
    assert actual.data_ptr() == x.data_ptr()
    assert torch.equal(x, expected)


def test_indexed_operations_fall_back_under_compile():
    x = torch.randn(1, 32, 128, device="cuda", dtype=torch.bfloat16)
    other = torch.randn_like(x)
    table = torch.randn(3, 6 * 128, device="cuda", dtype=torch.bfloat16)
    shift, scale, gate = table.chunk(6, dim=-1)[:3]
    indices = torch.arange(32, device="cuda") % 3

    def run(value):
        value = indexed_scale_shift_(value.clone(), shift, scale, indices)
        return indexed_gate_add_(value, gate, other, indices)

    def eager_reference(value):
        value = _scale_shift(value.clone(), shift, scale, indices)
        return _gate_add(value, gate, other, indices)

    expected = torch.compile(eager_reference, fullgraph=True)(x)
    actual = torch.compile(run, fullgraph=True)(x)

    assert torch.equal(actual, expected)


@pytest.mark.parametrize("shape", [(4, 2 * 14336), (1, 129, 2 * 14336)])
def test_packed_swiglu_is_bit_exact_without_calling_python_silu(shape, monkeypatch):
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    up, gate = x.chunk(2, dim=-1)
    expected = up * F.silu(gate)

    def unexpected_fallback(*args):
        raise AssertionError("eligible CUDA input unexpectedly used eager SiLU")

    monkeypatch.setattr(fused.F, "silu", unexpected_fallback)
    actual = fused_swiglu_proj(x)

    assert actual.shape == (*shape[:-1], 14336)
    assert actual.dtype == torch.bfloat16
    assert actual.is_contiguous()
    assert torch.equal(actual, expected)


def test_rms_norm_uses_native_for_matched_bf16_and_triton_for_mixed_dtype(monkeypatch):
    x = torch.randn(1, 257, 5376, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(5376, device="cuda", dtype=torch.bfloat16)
    expected = F.rms_norm(x, (5376,), weight, 1e-5)

    assert torch.equal(fused_rms_norm(x, weight, 1e-5), expected)

    weight_fp32 = weight.float()
    expected_mixed = F.rms_norm(x, (5376,), weight_fp32, 1e-5)

    def unexpected_native(*args):
        raise AssertionError("mixed-precision input unexpectedly used native RMSNorm")

    monkeypatch.setattr(fused.F, "rms_norm", unexpected_native)
    actual = fused_rms_norm(x, weight_fp32, 1e-5)

    torch.testing.assert_close(actual, expected_mixed, atol=0.05, rtol=0.02)


def test_empty_cuda_rows_do_not_launch_kernels():
    x = torch.empty(1, 0, 5376, device="cuda", dtype=torch.bfloat16)
    table = torch.empty(3, 5376, device="cuda", dtype=torch.bfloat16)
    indices = torch.empty(0, device="cuda", dtype=torch.long)

    assert indexed_scale_shift_(x, table, table, indices).shape == x.shape
    assert indexed_gate_add_(x, table, x, indices).shape == x.shape
    assert fused_swiglu_proj(torch.empty(1, 0, 28672, device="cuda")).shape == (1, 0, 14336)


@pytest.mark.parametrize("heads", [28, 56])
@pytest.mark.parametrize("seed", [0, 1, 42])
def test_qk_norm_rope_matches_h3_reference_with_strided_fused_qkv(heads, seed, monkeypatch):
    from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb

    torch.manual_seed(seed)
    batch, sequence, head_dim, rotary_dim = 1, 257, 128, 96
    qkv = torch.randn(batch, sequence, 3 * heads * head_dim, device="cuda", dtype=torch.bfloat16)
    query, key = [part.unflatten(-1, (heads, head_dim)) for part in qkv.chunk(3, dim=-1)[:2]]
    weight_q = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.2 + 1
    weight_k = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.2 + 1
    angles = torch.rand(sequence, rotary_dim, device="cuda") * 6
    cos, sin = angles.cos(), angles.sin()
    expected = []
    native_expected = []
    for x, weight in ((query, weight_q), (key, weight_k)):
        normalized = fused._triton_rms_norm(x, weight, 1e-5)
        expected.append(_apply_rotary_emb(normalized, cos, sin))
        native = F.rms_norm(x, (head_dim,), weight, 1e-5)
        native_expected.append(_apply_rotary_emb(native, cos, sin))

    def unexpected_fallback(*args):
        raise AssertionError("eligible strided Q/K unexpectedly used eager RoPE")

    monkeypatch.setattr(fused, "_apply_rotary_emb", unexpected_fallback, raising=False)
    actual_q = fused_qk_norm_rope(query, weight_q, cos, sin, 1e-5)
    actual_k = fused_qk_norm_rope(key, weight_k, cos, sin, 1e-5)

    for actual, reference, native in zip((actual_q, actual_k), expected, native_expected):
        assert actual.shape == reference.shape
        assert actual.is_contiguous()
        assert torch.equal(actual, reference)
        torch.testing.assert_close(actual, native, atol=2**-6, rtol=2**-6)
        assert (actual.float() - native.float()).abs().mean().item() < 2**-20
        assert torch.equal(actual[..., rotary_dim:], reference[..., rotary_dim:])
