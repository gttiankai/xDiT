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

"""int8 tensorwise(+ConvRot) 量化运行时（抽取自 gy_kDiT int8_convrot/checkpoint.py + runtime_linear.py）。

- ``dequantize_int8_convrot`` —— 单文件 checkpoint 的 eager 反量化参考语义。
- ``Int8ConvRotLinear`` —— 量化 ``nn.Module``：权重常驻量化态，forward 调 comfy_kitchen
  ``int8_linear``（激活 Hadamard 旋转 + 动态 per-row int8 量化 + int8 GEMM 融合反量化），
  并支持运行时 LoRA 低秩旁路（对齐 ComfyUI 运行时挂载语义，避免量化融合毁掉 turbo LoRA 增量）。

生产路径走 comfy_kitchen 的 CUDA kernel，不依赖 gy_kDiT 的 triton kernel，故本模块只依赖
torch + comfy_kitchen。
"""

import json
import os

import torch
from torch import nn

from .hadamard import build_hadamard

try:
    import comfy_kitchen as ck

    _CK_AVAILABLE = True
except ImportError:  # comfy_kitchen 未安装时延迟到构造报错(保持包可 import)
    ck = None
    _CK_AVAILABLE = False

COMFY_QUANT_SUFFIX = ".comfy_quant"

# 调试开关(env KDIT_H3_INT8_FORCE_DEQUANT=1):跳过 int8_linear,dequantize 后普通 matmul。
_FORCE_DEQUANT = os.environ.get("KDIT_H3_INT8_FORCE_DEQUANT", "0").lower().strip() in ("1", "true", "yes", "on")


def is_int8_convrot_state_dict(sd: dict) -> bool:
    return any(key.endswith(COMFY_QUANT_SUFFIX) for key in sd)


def _unrotate_weight(weight: torch.Tensor, group_size: int) -> torch.Tensor:
    """W_rot @ H per group —— Hadamard 对称正交，旋转与反旋转是同一算子。"""
    out_f, in_f = weight.shape
    return torch.matmul(
        weight.reshape(out_f, in_f // group_size, group_size),
        build_hadamard(group_size, device=weight.device, dtype=torch.float32).to(weight.dtype),
    ).reshape(out_f, in_f)


def dequantize_int8_convrot(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    meta: torch.Tensor,
    *,
    dtype: torch.dtype,
    dequant_device: str | None = None,
):
    """按该格式参考实现的 eager 后端语义反量化 int8(+convrot) 权重到目标 dtype。

    fp32 反量化 → Hadamard 反旋转（convrot）→ cast 到计算 dtype。``dequant_device="cuda"`` 时
    把 int8/scale 搬 GPU 做大矩阵乘（比 CPU 快），完成后回传 CPU；GPU 与 CPU 的 fp32 matmul
    因分块/FMA 差异**不保证**逐位相同，仅 fp32 精度等价。
    """
    conf = json.loads(meta.numpy().tobytes())
    params_conf = conf.get("params", {}) if isinstance(conf.get("params", {}), dict) else {}
    if conf.get("format") != "int8_tensorwise":
        raise ValueError(f"Unsupported int8 convrot quant format: {conf.get('format')!r}")
    on_gpu = dequant_device is not None and torch.cuda.is_available()
    dev = torch.device(dequant_device or "cpu") if on_gpu else qdata.device
    weight = qdata.to(device=dev, dtype=torch.float32) * scale.to(dev, torch.float32)
    if conf.get("convrot", params_conf.get("convrot", False)):
        group = int(conf.get("convrot_groupsize", params_conf.get("convrot_groupsize", 256)))
        weight = _unrotate_weight(weight, group)
    weight = weight.to(dtype)
    return weight.cpu() if on_gpu else weight


class Int8ConvRotLinear(nn.Module):
    """int8(+convrot)量化 Linear(``out = int8_linear(x, qdata, scale) + bias``)。

    参数以 checkpoint 原始存储 dtype 持有:

    - ``qdata``: int8 ``[out_features, in_features]``,convrot 旋转后的量化权重;
    - ``weight_scale``: fp32 ``[out_features, 1]``,per-row scale;
    - ``bias``: 可选,计算 dtype。

    forward 调 ``comfy_kitchen.int8_linear``(激活在线 Hadamard 旋转 + 动态 per-row 量化 +
    int8 GEMM 融合反量化),输出 ``out_dtype``(默认 bf16)。
    """

    def __init__(
        self,
        qdata: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        convrot_groupsize: int = 256,
        bias: torch.Tensor | None = None,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if not _CK_AVAILABLE:
            raise ImportError(
                "Int8ConvRotLinear 依赖 comfy_kitchen(pip install comfy-kitchen);未安装时无法运行 int8_linear。"
            )
        if qdata.dim() != 2 or qdata.dtype != torch.int8:
            raise ValueError(f"qdata 应为 int8 2D,实得 {qdata.dtype} {tuple(qdata.shape)}")
        self.out_features, self.in_features = qdata.shape
        self.convrot_groupsize = convrot_groupsize
        self.out_dtype = out_dtype
        # buffer:随 .to(device) 迁移;dtype 保护见 _apply。
        self.register_buffer("qdata", qdata)
        self.register_buffer("weight_scale", weight_scale.to(torch.float32))
        self.bias = nn.Parameter(bias.to(out_dtype), requires_grad=False) if bias is not None else None
        # 运行时 LoRA 旁路的 scale 表(因子本体是 lora_down_{i}/lora_up_{i} buffer),见 add_lora_bypass。
        self._lora_scales: list[float] = []

    def add_lora_bypass(self, down: torch.Tensor, up: torch.Tensor, scale: float) -> None:
        """注册运行时 LoRA 低秩旁路:forward 追加 ``scale·(x@downᵀ)@upᵀ``,int8 量化存储不动。

        量化层若走"反量化→加Δ→重量化"融合,turbo LoRA 增量会被两级舍入毁掉;旁路对齐 comfy
        运行时挂载语义(量化底模不动、低秩项精确追加)。``down``/``up`` 为 LoRA 原始因子
        ([rank, in] / [out, rank]),``scale`` 须已含 alpha/rank 与 strength。
        """
        if (
            down.dim() != 2
            or up.dim() != 2
            or down.shape[1] != self.in_features
            or up.shape[0] != self.out_features
            or down.shape[0] != up.shape[1]
        ):
            raise ValueError(
                f"LoRA 因子形状与层不匹配:down {tuple(down.shape)} up {tuple(up.shape)},"
                f"层 ({self.out_features}, {self.in_features})"
            )
        idx = len(self._lora_scales)
        self.register_buffer(f"lora_down_{idx}", down.to(device=self.qdata.device))
        self.register_buffer(f"lora_up_{idx}", up.to(device=self.qdata.device))
        self._lora_scales.append(float(scale))

    def _apply(self, fn, recurse=True):
        """只放行设备/布局迁移,拒绝量化存储的 dtype cast(int8 qdata 被 cast 直接破坏格式)。"""
        for name, buf in list(self._buffers.items()):
            if not (name in ("qdata", "weight_scale") or name.startswith(("lora_down_", "lora_up_"))):
                continue
            new = fn(buf)
            if new is not buf and new.dtype != buf.dtype:
                new = buf.to(device=new.device)
            if new is not buf:
                setattr(self, name, new)
        if self.bias is not None:
            new_bias = fn(self.bias.data)
            if new_bias is not self.bias.data:
                self.bias = nn.Parameter(new_bias, requires_grad=False)
        return self

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if _FORCE_DEQUANT:
            w = torch.ops.comfy_kitchen.dequantize_int8_convrot_weight(
                self.qdata, self.weight_scale, self.convrot_groupsize
            ).to(self.out_dtype)
            out = nn.functional.linear(input.to(w.dtype), w, self.bias)
        else:
            out = ck.int8_linear(
                input,
                self.qdata,
                self.weight_scale,
                self.bias,
                out_dtype=self.out_dtype,
                convrot=True,
                convrot_groupsize=self.convrot_groupsize,
            )
        for i, scale in enumerate(self._lora_scales):
            down = getattr(self, f"lora_down_{i}")
            up = getattr(self, f"lora_up_{i}")
            # diffusers 的 DiT 把 norm 层保持 fp32(_keep_in_fp32_modules),进入量化层的 input 可能是
            # fp32 而 LoRA 因子是 bf16。旁路计算前把输入对齐到 LoRA 因子 dtype,避免 matmul dtype 不匹配。
            lora_in = input.to(down.dtype)
            out.add_((lora_in @ down.t()) @ up.t(), alpha=scale)
        return out

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, out_dtype={self.out_dtype}, "
            f"convrot_groupsize={self.convrot_groupsize}"
        )
