"""RingAttention 的 FP8 K/V 通信；仅在 XDIT_FP8_COMM=1 的受支持路径调用。"""

import torch
import torch.nn.functional as F
import triton

from xfuser.logger import init_logger
from xfuser.model_executor.layers.fp8_a2a import (
    _BLOCK_R,
    _NUM_WARPS,
    _dequant_kernel,
    _quant_kernel,
)

logger = init_logger(__name__)
_logged_enabled = False


def _new_ring_comm(group):
    # Yunchang queries the current CUDA device at import time.
    from yunchang.ring.utils import RingComm

    return RingComm(group)


def _quant_kv(key, value):
    """将形状相同的 K/V 量化到一个 payload 和一组 per-token scale。"""
    if key.device.type != "cuda":
        raise RuntimeError("FP8 Ring communication requires CUDA tensors.")
    d = key.shape[-1]
    rows = key.numel() // d
    key2d = key.reshape(rows, d).contiguous()
    value2d = value.reshape(rows, d).contiguous()
    data = torch.empty(2 * rows, d, dtype=torch.float8_e4m3fn, device=key.device)
    scales = torch.empty(2 * rows, dtype=torch.uint16, device=key.device)
    grid = (triton.cdiv(rows, _BLOCK_R),)
    for index, tensor in enumerate((key2d, value2d)):
        offset = index * rows
        _quant_kernel[grid](
            tensor,
            data[offset : offset + rows],
            scales[offset : offset + rows],
            rows,
            d,
            BLOCK_R=_BLOCK_R,
            BLOCK_D=triton.next_power_of_2(d),
            num_warps=_NUM_WARPS,
        )
    return data, scales


def _dequant_kv(data, scales, shape):
    """一次反量化通信 payload，再拆成共享存储的 K/V。"""
    rows, d = data.shape
    if rows % 2:
        raise ValueError(f"FP8 Ring K/V payload must have an even row count, got {rows}.")
    rows_per_tensor = rows // 2
    output = torch.empty(rows, d, dtype=torch.bfloat16, device=data.device)
    grid = (triton.cdiv(rows, _BLOCK_R),)
    _dequant_kernel[grid](
        data,
        output,
        scales,
        rows,
        d,
        BLOCK_R=_BLOCK_R,
        BLOCK_D=triton.next_power_of_2(d),
        num_warps=_NUM_WARPS,
    )
    return (
        output[:rows_per_tensor].view(shape),
        output[rows_per_tensor:].view(shape),
    )


def _merge_step(out, lse, block_out, block_lse):
    """使用与 PyTorch Ring 模板相同的稳定 LSE 合并非因果分块。"""
    if block_lse.ndim == block_out.ndim - 1:
        block_lse = block_lse.unsqueeze(-1)
    if block_lse.ndim != block_out.ndim:
        raise ValueError(f"Ring attention LSE rank {block_lse.ndim} does not match output rank {block_out.ndim}.")
    block_out = block_out.to(torch.float32)
    block_lse = block_lse.to(torch.float32)
    if out is None:
        return block_out, block_lse
    out = out - F.sigmoid(block_lse - lse) * (out - block_out)
    lse = lse - F.logsigmoid(lse - block_lse)
    return out, lse


def fp8_ring_attention(
    attention_function,
    group,
    query,
    key,
    value,
    *,
    dropout_p=0.0,
    is_causal=False,
    joint_attn_kwargs=None,
    attention_kwargs=None,
):
    """以 FP8 轮换 K/V，本地 Sage 输入在通信后反量化，attention 数学不改为 FP8。"""
    global _logged_enabled
    if is_causal or joint_attn_kwargs is not None:
        raise NotImplementedError(
            "FP8 Ring communication currently requires non-causal attention without joint tensors."
        )
    if dropout_p not in (None, 0.0):
        raise NotImplementedError("FP8 Ring communication does not support dropout.")
    if query.dtype != torch.bfloat16 or key.dtype != torch.bfloat16 or value.dtype != torch.bfloat16:
        raise TypeError("FP8 Ring communication requires BF16 Q/K/V inputs.")
    if key.shape != value.shape or key.shape[-1] != query.shape[-1]:
        raise ValueError(f"FP8 Ring communication requires equal K/V shapes, got {key.shape} and {value.shape}.")

    comm = _new_ring_comm(group)
    if comm.world_size < 2:
        raise ValueError("FP8 Ring communication requires at least two ranks.")
    if not _logged_enabled:
        logger.info(
            "FP8 Ring communication enabled: per-token E4M3 K/V payloads with BF16 scales; "
            "SageAttention runs after dequantization."
        )
        _logged_enabled = True

    key = key.contiguous()
    value = value.contiguous()
    key_shape = key.shape
    rows_per_tensor = key.numel() // key.shape[-1]
    rows = 2 * rows_per_tensor
    d = key.shape[-1]
    wire_data, wire_scales = _quant_kv(key, value)

    out = None
    lse = None
    for step in range(comm.world_size):
        if step + 1 < comm.world_size:
            # uint8/scale 字节走 P2P；远程分片在后续 step 原样转发，不重复量化。
            next_data = comm.send_recv(wire_data.view(torch.uint8).flatten())
            next_scales = comm.send_recv(wire_scales.view(torch.uint8).flatten())
            comm.commit()

        if step > 0:
            key, value = _dequant_kv(wire_data, wire_scales, key_shape)

        block_out, block_lse, *_ = attention_function(
            query,
            key,
            value,
            dropout_p=dropout_p,
            is_causal=False,
            joint_attn_kwargs=None,
            attention_kwargs=attention_kwargs,
        )
        out, lse = _merge_step(out, lse, block_out, block_lse)

        if step + 1 < comm.world_size:
            comm.wait()
            wire_data = next_data.view(torch.float8_e4m3fn).reshape(rows, d)
            wire_scales = next_scales.view(torch.uint16)

    return out.to(query.dtype)
