# Copyright 2026 Tencent
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MiniMax-H3 的按需 Triton 融合；不支持的输入始终保留 PyTorch 语义。"""

import torch
import torch.nn.functional as F

try:
    from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb
except ImportError:
    _apply_rotary_emb = None

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = torch.version.hip is None
except ImportError:
    TRITON_AVAILABLE = False

_MAX_BLOCK_SIZE = 65536


if TRITON_AVAILABLE:

    @triton.jit
    def _round_bf16(value):
        bits = value.to(tl.int32, bitcast=True)
        rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
        return rounded.to(tl.float32, bitcast=True)

    @triton.jit
    def _scale_shift_kernel(
        x_ptr,
        shift_ptr,
        scale_ptr,
        indices_ptr,
        hidden,
        x_stride,
        shift_stride,
        scale_stride,
        indices_stride,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        columns = tl.arange(0, BLOCK)
        mask = columns < hidden
        index = tl.load(indices_ptr + row * indices_stride).to(tl.int64)
        x = tl.load(x_ptr + row * x_stride + columns, mask=mask, other=0.0).to(tl.float32)
        shift = tl.load(shift_ptr + index * shift_stride + columns, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(scale_ptr + index * scale_stride + columns, mask=mask, other=0.0).to(tl.float32)
        scale = _round_bf16(1.0 + scale)
        result = _round_bf16(_round_bf16(x * scale) + shift)
        tl.store(x_ptr + row * x_stride + columns, result, mask=mask)

    @triton.jit
    def _gate_add_kernel(
        x_ptr,
        gate_ptr,
        other_ptr,
        indices_ptr,
        hidden,
        x_stride,
        gate_stride,
        other_stride,
        indices_stride,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        columns = tl.arange(0, BLOCK)
        mask = columns < hidden
        index = tl.load(indices_ptr + row * indices_stride).to(tl.int64)
        x = tl.load(x_ptr + row * x_stride + columns, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(gate_ptr + index * gate_stride + columns, mask=mask, other=0.0).to(tl.float32)
        other = tl.load(other_ptr + row * other_stride + columns, mask=mask, other=0.0).to(tl.float32)
        result = _round_bf16(x + _round_bf16(gate * other))
        tl.store(x_ptr + row * x_stride + columns, result, mask=mask)

    @triton.jit
    def _rms_norm_kernel(
        x_ptr,
        out_ptr,
        weight_ptr,
        x_stride,
        out_stride,
        rows,
        COLS: tl.constexpr,
        BLOCK_COLS: tl.constexpr,
        eps,
        BLOCK_ROWS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        columns = tl.arange(0, BLOCK_COLS)
        mask = (row[:, None] < rows) & (columns[None, :] < COLS)
        offsets = row[:, None].to(tl.int64) * x_stride + columns[None, :]
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        variance = tl.sum(x * x, axis=1) / COLS
        rstd = 1.0 / tl.sqrt(variance + eps)
        weight = tl.load(weight_ptr + columns, mask=columns < COLS, other=0.0).to(tl.float32)
        result = x * rstd[:, None] * weight[None, :]
        out_offsets = row[:, None].to(tl.int64) * out_stride + columns[None, :]
        tl.store(out_ptr + out_offsets, result.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _swiglu_proj_kernel(x_ptr, out_ptr, inner, row_stride, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        columns = tl.arange(0, BLOCK)
        mask = columns < inner
        base = row * row_stride
        up = tl.load(x_ptr + base + columns, mask=mask, other=0.0)
        gate = tl.load(x_ptr + base + inner + columns, mask=mask, other=0.0).to(tl.float32)
        result = up * (gate * tl.sigmoid(gate)).to(up.dtype)
        tl.store(out_ptr + row * inner + columns, result, mask=mask)

    @triton.jit
    def _mul_rn_f32(x, y):
        # 阻止编译器把两次乘法和加法合成 FMA，保留 eager 的中间舍入点。
        return tl.inline_asm_elementwise(
            asm="mul.rn.f32 $0, $1, $2;",
            constraints="=f,f,f",
            args=[x, y],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _qk_norm_rope_kernel(
        out_ptr,
        x_ptr,
        weight_ptr,
        cos_ptr,
        sin_ptr,
        stride_b,
        stride_s,
        stride_h,
        heads,
        sequence,
        rows,
        head_dim,
        rotary_dim,
        half_rotary,
        eps,
        ROWS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row = pid * ROWS + tl.arange(0, ROWS)
        row_mask = row < rows
        columns = tl.arange(0, BLOCK_D)
        column_mask = columns < head_dim
        heads_per_sample = heads * sequence
        batch = row // heads_per_sample
        remainder = row % heads_per_sample
        seq = remainder // heads
        head = remainder % heads
        base = batch.to(tl.int64) * stride_b + seq.to(tl.int64) * stride_s + head.to(tl.int64) * stride_h
        offsets = base[:, None] + columns[None, :]
        mask = row_mask[:, None] & column_mask[None, :]
        out_dtype = out_ptr.dtype.element_ty
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        variance = tl.sum(x * x, axis=1) / head_dim
        rstd = 1.0 / tl.sqrt(variance + eps)
        weight = tl.load(weight_ptr + columns, mask=column_mask, other=0.0).to(tl.float32)
        normalized = (x * rstd[:, None] * weight[None, :]).to(out_dtype).to(tl.float32)

        rotary_mask = columns < rotary_dim
        first_half = columns < half_rotary
        partner = tl.where(first_half, columns + half_rotary, columns - half_rotary)
        partner_x = tl.load(
            x_ptr + base[:, None] + partner[None, :],
            mask=row_mask[:, None] & rotary_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        partner_weight = tl.load(weight_ptr + partner, mask=rotary_mask, other=0.0).to(tl.float32)
        partner_normalized = (partner_x * rstd[:, None] * partner_weight[None, :]).to(out_dtype).to(tl.float32)
        rotated = tl.where(first_half[None, :], -partner_normalized, partner_normalized)

        table_offsets = seq.to(tl.int64)[:, None] * rotary_dim + columns[None, :]
        table_mask = row_mask[:, None] & rotary_mask[None, :]
        cos = tl.load(cos_ptr + table_offsets, mask=table_mask, other=1.0).to(out_dtype).to(tl.float32)
        sin = tl.load(sin_ptr + table_offsets, mask=table_mask, other=0.0).to(out_dtype).to(tl.float32)
        product = _mul_rn_f32(normalized, cos).to(out_dtype).to(tl.float32)
        rotated_product = _mul_rn_f32(rotated, sin).to(out_dtype).to(tl.float32)
        rotated = (product + rotated_product).to(out_dtype).to(tl.float32)
        result = tl.where(rotary_mask[None, :], rotated, normalized)
        out_offsets = row.to(tl.int64)[:, None] * head_dim + columns[None, :]
        tl.store(out_ptr + out_offsets, result.to(out_dtype), mask=mask)


def _block_config(width):
    block = triton.next_power_of_2(width)
    if block > _MAX_BLOCK_SIZE:
        return None
    warps = 4
    if block >= 32768:
        warps = 32
    elif block >= 8192:
        warps = 16
    elif block >= 2048:
        warps = 8
    return block, warps


def _flatten_rows(x):
    if x.dim() == 2:
        return x
    if x.dim() == 3 and x.shape[0] == 1:
        return x[0]
    return None


def _eligible_modulation(x, indices, *tensors):
    if (
        not TRITON_AVAILABLE
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or not x.is_cuda
        or x.dtype is not torch.bfloat16
        or x.dim() != 2
        or x.stride(1) != 1
        or not indices.is_cuda
        or indices.dim() != 1
        or indices.numel() != x.shape[0]
    ):
        return False
    return all(
        tensor.is_cuda
        and tensor.dtype is torch.bfloat16
        and tensor.dim() == 2
        and tensor.stride(1) == 1
        and tensor.shape[1] == x.shape[1]
        for tensor in tensors
    )


def indexed_scale_shift_(x, shift, scale, indices):
    """执行 ``x * (1 + scale[indices]) + shift[indices]``，可安全时原地融合。"""
    rows = _flatten_rows(x)
    if rows is None or not _eligible_modulation(rows, indices, shift, scale):
        return x * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)
    if rows.shape[0] == 0:
        return x
    block, warps = _block_config(rows.shape[1])
    if block is None:
        return x * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)
    _scale_shift_kernel[(rows.shape[0],)](
        rows,
        shift,
        scale,
        indices,
        rows.shape[1],
        rows.stride(0),
        shift.stride(0),
        scale.stride(0),
        indices.stride(0),
        BLOCK=block,
        num_warps=warps,
    )
    return x


def indexed_gate_add_(x, gate, other, indices):
    """执行 ``x + gate[indices] * other``，可安全时原地融合。"""
    rows = _flatten_rows(x)
    other_rows = _flatten_rows(other)
    if (
        rows is None
        or other_rows is None
        or rows.shape != other_rows.shape
        or not _eligible_modulation(rows, indices, gate, other_rows)
    ):
        return x + gate.index_select(0, indices) * other
    if rows.shape[0] == 0:
        return x
    block, warps = _block_config(rows.shape[1])
    if block is None:
        return x + gate.index_select(0, indices) * other
    _gate_add_kernel[(rows.shape[0],)](
        rows,
        gate,
        other_rows,
        indices,
        rows.shape[1],
        rows.stride(0),
        gate.stride(0),
        other_rows.stride(0),
        indices.stride(0),
        BLOCK=block,
        num_warps=warps,
    )
    return x


def _triton_rms_norm(x, weight, eps):
    width = x.shape[-1]
    rows = x.reshape(-1, width).contiguous()
    out = torch.empty_like(rows)
    block, warps = _block_config(width)
    block_rows = 32 if width <= 512 else 1
    _rms_norm_kernel[(triton.cdiv(rows.shape[0], block_rows),)](
        rows,
        out,
        weight,
        rows.stride(0),
        out.stride(0),
        rows.shape[0],
        COLS=width,
        BLOCK_COLS=block,
        eps=eps,
        BLOCK_ROWS=block_rows,
        num_warps=warps,
    )
    return out.view(x.shape)


def fused_rms_norm(x, weight, eps):
    """匹配 dtype 保留原生 RMSNorm；原生不能融合的混合精度使用 Triton。"""
    if (
        TRITON_AVAILABLE
        and x.is_cuda
        and weight is not None
        and x.dtype in (torch.bfloat16, torch.float16)
        and weight.dtype is torch.float32
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and triton.next_power_of_2(x.shape[-1]) <= _MAX_BLOCK_SIZE
    ):
        return _triton_rms_norm(x, weight, eps)
    return F.rms_norm(x, (x.shape[-1],), weight, eps)


def fused_swiglu_proj(x):
    """直接读取 Diffusers 的 ``[up | gate]`` 投影并计算 ``up * silu(gate)``。"""
    if x.shape[-1] % 2:
        raise ValueError(f"packed SwiGLU expects an even trailing width, got {x.shape[-1]}")
    inner = x.shape[-1] // 2
    if (
        TRITON_AVAILABLE
        and x.is_cuda
        and x.is_contiguous()
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and triton.next_power_of_2(inner) <= _MAX_BLOCK_SIZE
    ):
        rows = x.view(-1, 2 * inner)
        out = x.new_empty(rows.shape[0], inner)
        if rows.shape[0] == 0:
            return out.view(*x.shape[:-1], inner)
        block, warps = _block_config(inner)
        _swiglu_proj_kernel[(rows.shape[0],)](
            rows,
            out,
            inner,
            rows.stride(0),
            BLOCK=block,
            num_warps=warps,
        )
        return out.view(*x.shape[:-1], inner)
    up, gate = x.chunk(2, dim=-1)
    return up * F.silu(gate)


def fused_qk_norm_rope(x, weight, cos, sin, eps):
    """在单个 kernel 中完成 H3 的 per-head RMSNorm 和 split-half RoPE。"""
    rotary_dim = cos.shape[-1] if cos.dim() == 2 else 0
    eligible = (
        TRITON_AVAILABLE
        and x.is_cuda
        and x.dtype is torch.bfloat16
        and x.dim() == 4
        and x.stride(-1) == 1
        and weight is not None
        and cos.is_contiguous()
        and sin.is_contiguous()
        and cos.shape == sin.shape
        and cos.shape[0] == x.shape[1]
        and 0 < rotary_dim <= x.shape[-1]
        and rotary_dim % 2 == 0
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
    )
    if not eligible:
        if _apply_rotary_emb is None:
            raise ImportError("MiniMax-H3 QKNormRoPE requires a Diffusers version with MiniMax-H3 support")
        return _apply_rotary_emb(F.rms_norm(x, (x.shape[-1],), weight, eps), cos, sin)

    batch, sequence, heads, head_dim = x.shape
    rows = batch * sequence * heads
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    if rows == 0:
        return out
    rows_per_program = 16
    _qk_norm_rope_kernel[(triton.cdiv(rows, rows_per_program),)](
        out,
        x,
        weight,
        cos,
        sin,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        heads,
        sequence,
        rows,
        head_dim,
        rotary_dim,
        rotary_dim // 2,
        float(eps),
        ROWS=rows_per_program,
        BLOCK_D=triton.next_power_of_2(head_dim),
        num_warps=8,
        num_stages=1,
    )
    return out
