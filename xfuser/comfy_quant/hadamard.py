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

"""int8 convrot 的 Hadamard 旋转工具（抽取自 gy_kDiT kdit/operations/quantization/int8_convrot/hadamard.py）。

归一化正则 Hadamard 矩阵构造 + per-group 旋转。正则 Hadamard 对称正交（H @ H = I），
旋转与反旋转是同一算子。旋转把 per-group 幅度拉均匀，正是 convrot 降低 int8 量化误差的机理。
"""

import torch

_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def build_hadamard(size: int, device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """构造归一化正则 Hadamard 矩阵（size 须为 4 的幂）。"""
    key = (size, str(device), dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    if size < 4 or (size & (size - 1)) != 0 or (size & 0x5555555555555555) == 0:
        raise ValueError(f"Regular Hadamard size must be a power of 4, got {size}")
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=dtype, device=device)
    h = h4
    current_size = 4
    while current_size < size:
        h = torch.kron(h, h4)
        current_size *= 4
    h = h / (size**0.5)
    _HADAMARD_CACHE[key] = h
    return h


def rotate_weight(weight: torch.Tensor, h: torch.Tensor, group_size: int) -> torch.Tensor:
    """权重 per-group 右旋转：``(W @ H)`` —— 离线（量化前）/ 反量化路径用。"""
    out_f, in_f = weight.shape
    if in_f % group_size != 0:
        raise ValueError(f"in_features {in_f} not divisible by group_size {group_size}")
    return torch.matmul(weight.reshape(out_f, in_f // group_size, group_size), h.T.to(weight.dtype)).reshape(
        out_f, in_f
    )


def rotate_activation(x: torch.Tensor, h: torch.Tensor, group_size: int) -> torch.Tensor:
    """激活 per-group 左旋转：``(X @ H)`` —— 在线（int8 量化前）用，与离线权重旋转配对。"""
    shape = x.shape
    if shape[-1] % group_size != 0:
        raise ValueError(f"features {shape[-1]} not divisible by group_size {group_size}")
    return torch.matmul(x.reshape(-1, shape[-1] // group_size, group_size), h.to(x.dtype)).reshape(shape)
