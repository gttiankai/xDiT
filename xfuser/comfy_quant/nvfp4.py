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

"""NVFP4(E2M1)block-scale 量化 Linear（抽取自 gy_kDiT operations/quantization/nvfp4/linear.py）。

权重常驻量化态,forward 内逐层反量化。设计对齐 ComfyUI ``mixed_precision_ops.Linear``
(``full_precision_matrix_mult=true``)的推理语义:

1. AWQ smoothing:``pre_quant_scale`` 逐元素乘进输入(反量化前,与 comfy 同方向同位置)。
2. weight-only 量化:激活不量化,每次 forward 把权重反量化到计算 dtype 后普通 matmul。
3. 量化张量 dtype 是存储格式的一部分:``_apply`` 只放行设备/布局迁移,拒绝 dtype cast。
"""

from __future__ import annotations

import torch
from torch import nn

try:
    import comfy_kitchen as ck

    _CK_AVAILABLE = True
except ImportError:  # comfy_kitchen 未安装时延迟到构造报错(保持包可 import)
    ck = None
    _CK_AVAILABLE = False


class Nvfp4Linear(nn.Module):
    """NVFP4 量化 Linear(``out = (input * pre_quant_scale) @ dequant(W)^T + bias``)。

    参数以 checkpoint 原始存储 dtype 持有:

    - ``qdata``: uint8 ``[out_features, in_features // 2]``,一字节打包两个 E2M1 值;
    - ``block_scale``: fp8_e4m3 ``[out_features, in_features // 16]``,16 元素一组的 micro-scale;
    - ``scale``: fp32 标量,per-tensor global scale(checkpoint 键 ``weight_scale_2``);
    - ``pre_quant_scale``: 可选 bf16 ``[in_features]``,AWQ 激活平滑;
    - ``bias``: 可选,计算 dtype。
    """

    def __init__(
        self,
        qdata: torch.Tensor,
        block_scale: torch.Tensor,
        scale: torch.Tensor,
        *,
        pre_quant_scale: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if not _CK_AVAILABLE:
            raise ImportError(
                "Nvfp4Linear 依赖 comfy_kitchen(pip install comfy-kitchen);未安装时无法反量化 NVFP4 权重。"
            )
        if qdata.dim() != 2 or qdata.dtype != torch.uint8:
            raise ValueError(f"qdata 应为 uint8 2D packed fp4,实得 {qdata.dtype} {tuple(qdata.shape)}")
        self.out_features, self.in_features = qdata.shape[0], qdata.shape[1] * 2
        self.compute_dtype = compute_dtype
        # buffer:随 .to(device) 迁移;dtype 保护见 _apply。
        self.register_buffer("qdata", qdata)
        self.register_buffer("block_scale", block_scale)
        self.register_buffer("scale", scale.to(torch.float32))
        if pre_quant_scale is not None:
            self.register_buffer("pre_quant_scale", pre_quant_scale)
        else:
            self.pre_quant_scale = None
        self.bias = nn.Parameter(bias.to(compute_dtype), requires_grad=False) if bias is not None else None

    def _apply(self, fn, recurse=True):
        """只放行设备/布局迁移,拒绝量化存储的 dtype cast。"""
        for name in ("qdata", "block_scale", "scale", "pre_quant_scale"):
            buf = getattr(self, name, None)
            if buf is None:
                continue
            new = fn(buf)
            if new is not buf and new.dtype != buf.dtype:
                # dtype cast 被拒:从原值重做纯设备/布局迁移,保持存储 dtype。
                new = buf.to(device=new.device)
            if new is not buf:
                setattr(self, name, new)
        if self.bias is not None:
            new_bias = fn(self.bias.data)
            if new_bias is not self.bias.data:
                self.bias = nn.Parameter(new_bias, requires_grad=False)
        return self

    def dequantized_weight(self) -> torch.Tensor:
        """把量化权重反量化到计算 dtype(每次调用重新计算,不缓存)。"""
        return ck.dequantize_nvfp4(self.qdata, self.scale, self.block_scale, self.compute_dtype)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        x = input
        pqs = self.pre_quant_scale
        if pqs is not None:
            # AWQ smoothing:与 comfy 同方向同位置(反量化前乘进输入)。
            x = x * pqs.to(dtype=x.dtype)
        return nn.functional.linear(x, self.dequantized_weight(), self.bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, compute_dtype={self.compute_dtype}, "
            f"pre_quant_scale={self.pre_quant_scale is not None}"
        )
