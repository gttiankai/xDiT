"""可选 FP8 Ulysses 通信（仅在 XDIT_FP8_COMM=1 时经 usp 门控调用）。

通用 fp8_all_to_all_single 保留给已有分离式路径。H3 命中的 combined-QKV 与
attention output 使用真融合 pack/unpack：pack 直接按输入 stride 读取 head-major
张量，一次完成 per-token 量化与 dst_rank 重排；unpack 将反量化与接收侧重排合并，
直接写最终 USP 布局。data（fp8）与 per-token scale 各走一次 all_to_all_single，
attention kernel 无感知，通信前后均不物化 bf16 permute 拷贝。
"""

import torch
import torch.distributed as dist
import triton
import triton.language as tl

_BLOCK_R = 32
_NUM_WARPS = 4


@triton.jit
def _quant_kernel(X, DATA, SCALES, n_rows, D, BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    rows = (pid * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)  # int64 防超长序列指针溢出
    rmask = rows < n_rows
    cols = tl.arange(0, BLOCK_D)
    cmask = cols < D
    mask = rmask[:, None] & cmask[None, :]
    x = tl.load(X + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-8)
    scale = (amax / 448.0).to(tl.bfloat16)
    y = x / scale.to(tl.float32)[:, None]
    y = tl.minimum(tl.maximum(y, -448.0), 448.0)
    tl.store(DATA + rows[:, None] * D + cols[None, :], y.to(tl.float8e4nv), mask=mask)
    tl.store(SCALES + rows, scale.to(tl.uint16, bitcast=True), mask=rmask)


@triton.jit
def _dequant_kernel(DATA, Y, SCALES, n_rows, D, BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    rows = (pid * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
    rmask = rows < n_rows
    cols = tl.arange(0, BLOCK_D)
    cmask = cols < D
    mask = rmask[:, None] & cmask[None, :]
    x = tl.load(DATA + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    s = tl.load(SCALES + rows, mask=rmask, other=0)
    scale = s.to(tl.bfloat16, bitcast=True).to(tl.float32)
    tl.store(Y + rows[:, None] * D + cols[None, :], (x * scale[:, None]).to(tl.bfloat16), mask=mask)


def _quant(x):
    """x [..., D] bf16 → (data [rows, D] fp8, scale [rows] uint16(bf16 bitcast))，分离不打包。"""
    *row_shape, d = x.shape
    x2d = x.reshape(-1, d).contiguous()
    rows = x2d.shape[0]
    data = torch.empty(rows, d, dtype=torch.float8_e4m3fn, device=x.device)
    scale = torch.empty(rows, dtype=torch.uint16, device=x.device)
    grid = (triton.cdiv(rows, _BLOCK_R),)
    _quant_kernel[grid](
        x2d, data, scale, rows, d, BLOCK_R=_BLOCK_R, BLOCK_D=triton.next_power_of_2(d), num_warps=_NUM_WARPS
    )
    return data, scale


def fp8_all_to_all_single(x, group):
    """与 usp._sdpa_all_to_all_single 同语义，但以 fp8 传输（per-token 量化 + scale 分离）。

    x 为调用方 permute 后的通信张量（最后一维为 head_dim）。data 与 scale 均按行等分，
    all_to_all_single 的等分边界一致，接收侧按行对齐反量化。
    """
    x_shape = x.shape
    data, scale = _quant(x)
    rows, d = data.shape
    # data：fp8 → uint8 view 传输（NCCL 对 fp8 collective 支持不一，uint8 同宽度最稳）。
    data_flat = data.flatten().view(torch.uint8)
    # 用原生 all_to_all_single（本路径仅 eager / no-compile 启用）。
    out_data = torch.empty_like(data_flat)
    dist.all_to_all_single(out_data, data_flat, group=group)
    # scale 为 uint16，NCCL 不支持该类型，view 成 uint8 传输后还原为 uint16。
    scale_bytes = scale.view(torch.uint8)
    out_scale = torch.empty_like(scale_bytes)
    dist.all_to_all_single(out_scale, scale_bytes, group=group)
    out_scale = out_scale.view(torch.uint16)
    out_data = out_data.view(torch.float8_e4m3fn).reshape(rows, d)
    y = torch.empty(rows, d, dtype=torch.bfloat16, device=x.device)
    grid = (triton.cdiv(rows, _BLOCK_R),)
    _dequant_kernel[grid](
        out_data, y, out_scale, rows, d, BLOCK_R=_BLOCK_R, BLOCK_D=triton.next_power_of_2(d), num_warps=_NUM_WARPS
    )
    return y.view(x_shape)


@triton.jit
def _qkv_pack_kernel(
    Q,
    K,
    V,
    PAYLOAD,
    SCALES,
    S,
    HL,
    D,
    LOCAL_ROWS,
    M,
    Q_SB,
    Q_SH,
    Q_SS,
    Q_SD,
    K_SB,
    K_SH,
    K_SS,
    K_SD,
    V_SB,
    V_SH,
    V_SS,
    V_SD,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    dst = tl.program_id(1)
    rows = (pid * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
    rmask = rows < LOCAL_ROWS
    b = rows // (HL * S)
    rem = rows % (HL * S)
    hl = rem // S
    s = rem % S
    h = dst * HL + hl
    cols = tl.arange(0, BLOCK_D)
    cmask = cols < D
    mask = rmask[:, None] & cmask[None, :]
    for t in tl.static_range(3):
        ptr = Q
        sb, sh, ss, sd = Q_SB, Q_SH, Q_SS, Q_SD
        if t == 1:
            ptr = K
            sb, sh, ss, sd = K_SB, K_SH, K_SS, K_SD
        if t == 2:
            ptr = V
            sb, sh, ss, sd = V_SB, V_SH, V_SS, V_SD
        x = tl.load(
            ptr + b[:, None] * sb + h[:, None] * sh + s[:, None] * ss + cols[None, :] * sd,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-8)
        scale = (amax / 448.0).to(tl.bfloat16)
        y = x / scale.to(tl.float32)[:, None]
        y = tl.minimum(tl.maximum(y, -448.0), 448.0)
        m = t * LOCAL_ROWS + rows
        tl.store(PAYLOAD + (dst * M + m[:, None]) * D + cols[None, :], y.to(tl.float8e4nv), mask=mask)
        tl.store(SCALES + dst * M + m, scale.to(tl.uint16, bitcast=True), mask=rmask)


@triton.jit
def _qkv_unpack_kernel(
    PAYLOAD,
    SCALES,
    OUT,
    S,
    S_FULL,
    HL,
    D,
    LOCAL_ROWS,
    M,
    OUT_ROWS,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = (pid * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
    rmask = rows < OUT_ROWS
    b = rows // (HL * S_FULL)
    rem = rows % (HL * S_FULL)
    hl = rem // S_FULL
    s_global = rem % S_FULL
    src = s_global // S
    s = s_global % S
    cols = tl.arange(0, BLOCK_D)
    cmask = cols < D
    mask = rmask[:, None] & cmask[None, :]
    for t in tl.static_range(3):
        m = t * LOCAL_ROWS + (b * HL + hl) * S + s
        offset = src * M + m
        x = tl.load(PAYLOAD + offset[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        scale_bits = tl.load(SCALES + offset, mask=rmask, other=0)
        scale = scale_bits.to(tl.bfloat16, bitcast=True).to(tl.float32)
        tl.store(
            OUT + t * OUT_ROWS * D + rows[:, None] * D + cols[None, :],
            (x * scale[:, None]).to(tl.bfloat16),
            mask=mask,
        )


@triton.jit
def _output_pack_kernel(
    X,
    PAYLOAD,
    SCALES,
    B,
    S_FULL,
    S_LOCAL,
    HL,
    D,
    M,
    TOTAL_ROWS,
    X_SB,
    X_SH,
    X_SS,
    X_SD,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = (pid * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
    rmask = rows < TOTAL_ROWS
    g = rows // HL
    hl = rows % HL
    b = g // S_FULL
    s_global = g % S_FULL
    dst = s_global // S_LOCAL
    s_local = s_global % S_LOCAL
    m = (s_local * B + b) * HL + hl
    cols = tl.arange(0, BLOCK_D)
    cmask = cols < D
    mask = rmask[:, None] & cmask[None, :]
    x = tl.load(
        X + b[:, None] * X_SB + hl[:, None] * X_SH + s_global[:, None] * X_SS + cols[None, :] * X_SD,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-8)
    scale = (amax / 448.0).to(tl.bfloat16)
    y = x / scale.to(tl.float32)[:, None]
    y = tl.minimum(tl.maximum(y, -448.0), 448.0)
    tl.store(PAYLOAD + (dst * M)[:, None] * D + m[:, None] * D + cols[None, :], y.to(tl.float8e4nv), mask=mask)
    tl.store(SCALES + dst * M + m, scale.to(tl.uint16, bitcast=True), mask=rmask)


@triton.jit
def _output_unpack_kernel(
    PAYLOAD,
    SCALES,
    OUT,
    B,
    S_LOCAL,
    H_FULL,
    HL,
    D,
    M,
    OUT_ROWS,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = (pid * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
    rmask = rows < OUT_ROWS
    b = rows // (H_FULL * S_LOCAL)
    rem = rows % (H_FULL * S_LOCAL)
    h = rem // S_LOCAL
    s_local = rem % S_LOCAL
    src = h // HL
    hl = h % HL
    m = (s_local * B + b) * HL + hl
    offset = src * M + m
    cols = tl.arange(0, BLOCK_D)
    cmask = cols < D
    mask = rmask[:, None] & cmask[None, :]
    x = tl.load(PAYLOAD + offset[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    scale_bits = tl.load(SCALES + offset, mask=rmask, other=0)
    scale = scale_bits.to(tl.bfloat16, bitcast=True).to(tl.float32)
    tl.store(OUT + rows[:, None] * D + cols[None, :], (x * scale[:, None]).to(tl.bfloat16), mask=mask)


def _exchange_payload(payload, scales, group):
    payload_bytes = payload.view(torch.uint8)
    out_payload_bytes = torch.empty_like(payload_bytes)
    dist.all_to_all_single(out_payload_bytes, payload_bytes, group=group)
    scale_bytes = scales.view(torch.uint8)
    out_scale_bytes = torch.empty_like(scale_bytes)
    dist.all_to_all_single(out_scale_bytes, scale_bytes, group=group)
    return out_payload_bytes.view(torch.float8_e4m3fn), out_scale_bytes.view(torch.uint16)


def fp8_combined_qkv_all_to_all(q, k, v, group):
    """head-major Q/K/V 的量化、dst 重排、通信与接收重排融合，直接返回原 USP 输出布局。"""
    world_size = dist.get_world_size(group)
    b, h, s, d = q.shape
    hl = h // world_size
    local_rows = b * hl * s
    m = 3 * local_rows
    payload = torch.empty(world_size, m, d, dtype=torch.float8_e4m3fn, device=q.device)
    scales = torch.empty(world_size, m, dtype=torch.uint16, device=q.device)
    grid = (triton.cdiv(local_rows, _BLOCK_R), world_size)
    _qkv_pack_kernel[grid](
        q,
        k,
        v,
        payload,
        scales,
        s,
        hl,
        d,
        local_rows,
        m,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        BLOCK_R=_BLOCK_R,
        BLOCK_D=triton.next_power_of_2(d),
        num_warps=_NUM_WARPS,
    )
    payload, scales = _exchange_payload(payload, scales, group)

    s_full = world_size * s
    out_rows = b * hl * s_full
    out = torch.empty(3, b, hl, s_full, d, dtype=torch.bfloat16, device=q.device)
    grid = (triton.cdiv(out_rows, _BLOCK_R),)
    _qkv_unpack_kernel[grid](
        payload,
        scales,
        out,
        s,
        s_full,
        hl,
        d,
        local_rows,
        m,
        out_rows,
        BLOCK_R=_BLOCK_R,
        BLOCK_D=triton.next_power_of_2(d),
        num_warps=_NUM_WARPS,
    )
    return out.unbind(0)


def fp8_output_all_to_all(x, group):
    """attention 输出的量化、seq 重排、通信与 head 拼接融合，保持 head-major 输入输出。"""
    world_size = dist.get_world_size(group)
    b, hl, s_full, d = x.shape
    s_local = s_full // world_size
    m = s_local * b * hl
    total_rows = b * s_full * hl
    payload = torch.empty(world_size, m, d, dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty(world_size, m, dtype=torch.uint16, device=x.device)
    grid = (triton.cdiv(total_rows, _BLOCK_R),)
    _output_pack_kernel[grid](
        x,
        payload,
        scales,
        b,
        s_full,
        s_local,
        hl,
        d,
        m,
        total_rows,
        *x.stride(),
        BLOCK_R=_BLOCK_R,
        BLOCK_D=triton.next_power_of_2(d),
        num_warps=_NUM_WARPS,
    )
    payload, scales = _exchange_payload(payload, scales, group)

    h_full = world_size * hl
    out_rows = b * h_full * s_local
    out = torch.empty(b, h_full, s_local, d, dtype=torch.bfloat16, device=x.device)
    grid = (triton.cdiv(out_rows, _BLOCK_R),)
    _output_unpack_kernel[grid](
        payload,
        scales,
        out,
        b,
        s_local,
        h_full,
        hl,
        d,
        m,
        out_rows,
        BLOCK_R=_BLOCK_R,
        BLOCK_D=triton.next_power_of_2(d),
        num_warps=_NUM_WARPS,
    )
    return out
