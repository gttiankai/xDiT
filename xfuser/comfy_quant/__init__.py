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

"""ComfyUI 单文件量化 checkpoint 支持（抽取自 gy_kDiT，剥离 kdit 重依赖）。

让 xDiT 的 MiniMax-H3 能直接加载并计算当前 ComfyUI 单卡生产用的量化单文件：
- DiT: int8_convrot（``Int8ConvRotLinear``，走 comfy_kitchen int8_linear，量化常驻）
- TE:  nvfp4_awq（``Nvfp4Linear``，走 comfy_kitchen dequantize_nvfp4，量化常驻）
- VAE: ComfyUI 单文件 → diffusers 命名转换

只依赖 torch / comfy_kitchen / safetensors / accelerate / transformers。
"""

from .hadamard import build_hadamard, rotate_activation, rotate_weight
from .int8_convrot import (
    COMFY_QUANT_SUFFIX,
    Int8ConvRotLinear,
    dequantize_int8_convrot,
    is_int8_convrot_state_dict,
)
from .nvfp4 import Nvfp4Linear
from .single_file import (
    convert_h3_audio_vae_comfy_state_dict,
    convert_h3_dit_state_dict,
    convert_h3_dit_state_dict_int8_runtime,
    convert_h3_text_state_dict,
    convert_h3_video_vae_comfy_state_dict,
    detect_h3_te_quant_format,
    load_h3_dit_single_file_int8,
    load_h3_text_encoder_single_file,
    load_h3_text_encoder_single_file_nvfp4,
    load_h3_turbo_lora,
    patch_h3_te_conditioning,
)

__all__ = [
    "COMFY_QUANT_SUFFIX",
    "Int8ConvRotLinear",
    "Nvfp4Linear",
    "build_hadamard",
    "convert_h3_audio_vae_comfy_state_dict",
    "convert_h3_dit_state_dict",
    "convert_h3_dit_state_dict_int8_runtime",
    "convert_h3_text_state_dict",
    "convert_h3_video_vae_comfy_state_dict",
    "dequantize_int8_convrot",
    "detect_h3_te_quant_format",
    "is_int8_convrot_state_dict",
    "load_h3_dit_single_file_int8",
    "load_h3_text_encoder_single_file",
    "load_h3_text_encoder_single_file_nvfp4",
    "load_h3_turbo_lora",
    "patch_h3_te_conditioning",
    "rotate_activation",
    "rotate_weight",
]
