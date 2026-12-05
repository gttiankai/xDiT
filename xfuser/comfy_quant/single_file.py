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

"""ComfyUI 单文件 checkpoint → diffusers/HF 装配（抽取自 gy_kDiT kdit/utils/comfy_single_file.py）。

承载 H3 DiT / TE / 视频VAE / 音频VAE 的 key 映射与量化层装配。剥离了 gy_kDiT 对 kdit.utils
（log/load/prefetch）的依赖：log→标准 logging、load_state_dict→原生 model.load_state_dict、
maybe_prefetch_file→移除。量化层来自本包 int8_convrot / nvfp4。

各函数保持与 gy_kDiT 逐位一致的数值语义（SwiGLU 半块交换、QKV 头交错拆分、adaln fp32、
NVFP4/int8 量化常驻等）。
"""

import json
import logging
import os
import re
from collections.abc import Callable

import safetensors.torch
import torch
from accelerate import init_empty_weights
from transformers import AutoConfig

from .int8_convrot import Int8ConvRotLinear, dequantize_int8_convrot
from .nvfp4 import Nvfp4Linear

log = logging.getLogger(__name__)

# ───────────────────────────── H3 DiT ─────────────────────────────

_BLOCK_RE = re.compile(r"^blocks\.(\d+)\.")
_REFINER_RE = re.compile(r"^token_refiner\.blocks\.(\d+)\.")

# DiT 曲线版（pruned）checkpoint 里 adaln 投影存 fp16；参考实现以 fp32 模块承载（fp32 计算）。
_ADLN_FP32_KEYS = (".adaln_proj.linear.", "final_layer.adaln_proj.")


def _dit_target_dtype(key: str, default_dtype: torch.dtype) -> torch.dtype:
    if any(pat in key for pat in _ADLN_FP32_KEYS):
        return torch.float32
    return default_dtype


def _swap_swiglu_halves(value: torch.Tensor) -> torch.Tensor:
    """该格式 MLP fc1 存储序 [gate|up]（silu 作用前半），diffusers SwiGLU 约定 [hidden|gate]
    （silu 作用后半）。加载单文件 checkpoint 时交换两半对齐 diffusers 语义。"""
    if value.dim() != 2 or value.shape[0] % 2 != 0:
        raise ValueError(f"swiglu fc1 weight must be 2D with even out_features, got {tuple(value.shape)}")
    half = value.shape[0] // 2
    return torch.cat([value[half:], value[:half]], dim=0)


def _rewrite_dit_prefix(key: str) -> str | None:
    if key == "rope.inv_freq":
        return None
    key = key.replace("video_patch_proj.", "proj_in.", 1)
    key = key.replace("audio_patch_proj.", "audio_proj_in.", 1)
    key = key.replace("condition_proj.", "context_embedder.", 1)
    key = key.replace("time_embedder.proj_in.", "time_embedder.linear_1.", 1)
    key = key.replace("time_embedder.proj_out.", "time_embedder.linear_2.", 1)
    key = key.replace("final_layer.norm.", "norm_out.norm.", 1)
    key = key.replace("final_layer.adaln_proj.", "norm_out.", 1)
    key = key.replace("final_layer.video_out.", "proj_out.", 1)
    key = key.replace("final_layer.audio_out.", "audio_proj_out.", 1)
    key = _BLOCK_RE.sub(r"transformer_blocks.\1.", key)
    key = _REFINER_RE.sub(r"token_refiner.refiner_blocks.\1.", key)
    key = key.replace(".attn.qkv_proj.", ".attn.to_qkv.")
    key = key.replace(".attn.q_norm.", ".attn.norm_q.")
    key = key.replace(".attn.k_norm.", ".attn.norm_k.")
    key = key.replace(".attn.out_proj.", ".attn.to_out.0.")
    key = key.replace(".mlp.fc1.", ".ff.net.0.proj.")
    key = key.replace(".mlp.fc2.", ".ff.net.2.")
    return key


def is_pruned_adaln_state_dict(sd: dict) -> bool:
    return "adaln_t_table" in sd


def convert_h3_dit_state_dict(
    sd: dict, *, dtype: torch.dtype = torch.bfloat16, dequant_device: str | None = None
) -> dict:
    """Convert 单文件 H3 DiT/pruned-int8 keys to diffusers transformer keys（int8 反量化为普通权重）。"""
    out: dict = {}
    skip: set[str] = set()
    for key, value in list(sd.items()):
        if key in skip or key.endswith(".weight_scale") or key.endswith(".comfy_quant"):
            continue
        if key.endswith(".weight") or key.endswith(".bias"):
            base = key[: -len(".bias")] if key.endswith(".bias") else key[: -len(".weight")]
            meta = sd.get(f"{base}.comfy_quant")
            scale = sd.get(f"{base}.weight_scale")
            if meta is not None and scale is not None:
                value = dequantize_int8_convrot(
                    value, scale, meta, dtype=_dit_target_dtype(key, dtype), dequant_device=dequant_device
                )
                skip.update({f"{base}.weight_scale", f"{base}.comfy_quant"})
            elif any(pat in key for pat in _ADLN_FP32_KEYS):
                value = value.to(torch.float32)

        target = _rewrite_dit_prefix(key)
        if target is not None:
            if target.endswith(".ff.net.0.proj.weight"):
                value = _swap_swiglu_halves(value)
            out[target] = value
    return out


def convert_h3_dit_state_dict_int8_runtime(
    sd: dict, *, out_dtype: torch.dtype = torch.bfloat16
) -> tuple[dict, dict[str, Int8ConvRotLinear]]:
    """int8 运行时路径的 H3 DiT checkpoint 转换:量化层**不物化**,包装为 ``Int8ConvRotLinear``。

    带 ``.comfy_quant`` 的层保留 int8 qdata + per-row scale + convrot 元数据,forward 走
    comfy_kitchen ``int8_linear``(权重常驻量化态)。返回 ``(plain_sd, quant_modules)``:
    plain_sd 走 load_state_dict;quant_modules 键为 rename 后的 diffusers 模块路径(调用方替换
    对应 nn.Linear)。
    """
    plain: dict = {}
    quant: dict[str, dict] = {}
    skip: set[str] = set()
    for key, value in list(sd.items()):
        if key in skip or key.endswith(".weight_scale") or key.endswith(".comfy_quant"):
            continue
        if not (key.endswith(".weight") or key.endswith(".bias")):
            target = _rewrite_dit_prefix(key)
            if target is not None:
                plain[target] = value
            continue
        base = key[: -len(".bias")] if key.endswith(".bias") else key[: -len(".weight")]
        meta = sd.get(f"{base}.comfy_quant")
        scale = sd.get(f"{base}.weight_scale")
        target = _rewrite_dit_prefix(key)
        if target is None:
            continue

        # adaln fp32 投影:仅 **未量化** 存储(pruned 曲线版存 fp16)才物化上采 fp32;量化 adaln
        # (原版 33B)保持量化常驻走 Int8ConvRotLinear。
        if meta is None and any(pat in key for pat in _ADLN_FP32_KEYS):
            if target is not None:
                plain[target] = value.to(torch.float32)
            continue

        if meta is not None and scale is not None:
            # 量化层:qdata/scale/bias 按 rename 后基路径收集,稍后统一构建 Int8ConvRotLinear。
            mod_base = target[: -len(".weight")] if key.endswith(".weight") else target[: -len(".bias")]
            if target.endswith(".ff.net.0.proj.weight"):
                # swiglu fc1 存储序交换时 per-row weight_scale 必须跟着交换。
                value = _swap_swiglu_halves(value)
                scale = _swap_swiglu_halves(scale)
            elif target.endswith(".ff.net.0.proj.bias"):
                value = _swap_swiglu_halves(value)
            entry = quant.setdefault(mod_base, {})
            if key.endswith(".weight"):
                conf = json.loads(meta.numpy().tobytes()) if isinstance(meta, torch.Tensor) else {}
                entry["qdata"] = value
                entry["weight_scale"] = scale
                entry["groupsize"] = int(conf.get("convrot_groupsize", 256))
                skip.update({f"{base}.weight_scale", f"{base}.comfy_quant"})
            else:
                entry["bias"] = value
            continue

        # 非量化权重:fc1 swiglu 两半交换;adaln 层上采 fp32,其余原样。
        if target.endswith(".ff.net.0.proj.weight"):
            value = _swap_swiglu_halves(value)
        if any(pat in key for pat in _ADLN_FP32_KEYS):
            value = value.to(torch.float32)
        plain[target] = value

    modules = {}
    for mod_base, parts in quant.items():
        # adaln 调制投影(量化常驻):调制全程 fp32,用 fp32 输出保持同等语义;其余量化层 bf16。
        mod_out_dtype = (
            torch.float32 if (".adaln_proj.linear" in mod_base or mod_base == "norm_out.linear") else out_dtype
        )
        modules[mod_base] = Int8ConvRotLinear(
            parts["qdata"],
            parts["weight_scale"],
            convrot_groupsize=parts.get("groupsize", 256),
            bias=parts.get("bias"),
            out_dtype=mod_out_dtype,
        )
    return plain, modules


def _set_submodule(model: torch.nn.Module, path: str, module: torch.nn.Module) -> None:
    """按点分路径替换子模块(数字段按 ModuleList 索引);目标不存在时响亮抛错。"""
    parts = path.split(".")
    parent = model
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    last = parts[-1]
    # 先探测目标确实存在(防结构变化后静默挂错位置)。
    _ = parent[int(last)] if last.isdigit() else getattr(parent, last)
    if last.isdigit():
        parent[int(last)] = module
    else:
        setattr(parent, last, module)


def load_h3_dit_single_file_int8(
    checkpoint_path: str,
    model: torch.nn.Module,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.nn.Module:
    """把 ComfyUI int8_convrot DiT 单文件装配进已按 diffusers 结构(meta)构建、并已
    ``fuse_qkv_projections()`` 的 transformer。

    流程:读单文件 → convert_h3_dit_state_dict_int8_runtime → plain_sd load_state_dict(assign)
    + quant_modules 逐路径替换 nn.Linear。量化层常驻量化态,不物化 bf16。

    ``model`` 须已是目标 diffusers/xFuser transformer 实例(通常 meta/init_empty 构建 + fuse)。
    返回装配后的 model(未 .to(device),由调用方决定设备)。
    """
    # diffusers 的 fuse_qkv_projections 创建融合 to_qkv 但**保留**分离的 to_q/to_k/to_v 模块
    # (留作 unfuse 后路)。ComfyUI 单文件只有融合 qkv_proj(→to_qkv),没有分离权重,故装配前删除
    # 这些残留模块:它们由量化 to_qkv 接管,fused_projections=True 时 forward 只走 to_qkv。
    for m in model.modules():
        if getattr(m, "fused_projections", False):
            for name in ("to_q", "to_k", "to_v"):
                if hasattr(m, name):
                    delattr(m, name)

    sd = safetensors.torch.load_file(checkpoint_path, device="cpu")
    plain_sd, quant_mods = convert_h3_dit_state_dict_int8_runtime(sd, out_dtype=out_dtype)
    load_result = model.load_state_dict(plain_sd, strict=False, assign=True)
    quant_prefixes = tuple(f"{b}." for b in quant_mods)
    real_missing = [k for k in load_result.missing_keys if not k.startswith(quant_prefixes)]
    if real_missing:
        raise RuntimeError(f"H3 DiT int8 加载缺失 {len(real_missing)} 个非量化参数(前 10): {real_missing[:10]}")
    for path, mod in quant_mods.items():
        _set_submodule(model, path, mod)
    log.info(f"H3 DiT(int8 单文件): {len(quant_mods)} 层 Int8ConvRotLinear 常驻量化态, plain 键 {len(plain_sd)} 个")
    return model


# ───────────────────────────── H3 视频 VAE ─────────────────────────────

_VAE_DEC_NUM_HEADS = 32  # decoder_num_attention_heads
_VAE_ENC_DOWN_RE = re.compile(r"^encoder\.down\.(\d+)\.block\.(\d+)\.")
_VAE_ENC_DS_RE = re.compile(r"^encoder\.down\.(\d+)\.downsample\.conv\.")
_VAE_QKV_SUFFIXES = (".attn.to_qkv.weight", ".attn.to_qkv.bias")
_VAE_DROP_KEYS = ("decoder.mask_token", "latents_mean", "latents_std")


def _split_head_interleaved_qkv(value: torch.Tensor, num_heads: int = _VAE_DEC_NUM_HEADS) -> tuple:
    """comfy 头交错融合的 to_qkv([H*3*hd, ...],每头内 q,k,v 连续)→ (to_q, to_k, to_v)。"""
    rest = value.shape[1:]
    grouped = value.view(num_heads, 3, -1, *rest)
    return tuple(grouped[:, i].reshape(-1, *rest).contiguous() for i in range(3))


def convert_h3_video_vae_comfy_state_dict(
    sd: dict,
) -> tuple[dict, tuple[tuple[float, ...], tuple[float, ...]]]:
    """comfy 生产单文件视频 VAE → diffusers ``AutoencoderKLMiniMaxH3`` state_dict。

    返回 ``(converted, (latents_mean, latents_std))``;latents 取自文件内嵌张量,须作构造参数传入。
    """
    latents_mean = tuple(float(x) for x in sd["latents_mean"].float())
    latents_std = tuple(float(x) for x in sd["latents_std"].float())
    out: dict = {}
    for key, value in sd.items():
        if key in _VAE_DROP_KEYS:
            if key == "decoder.mask_token" and not bool((value == 0).all()):
                raise ValueError("decoder.mask_token 非全零,与 diffusers decoder 的 zeros token 语义不等价,拒绝丢弃")
            continue
        qkv_suffix = next((s for s in _VAE_QKV_SUFFIXES if key.endswith(s)), None)
        if qkv_suffix is not None:
            base = key[: -len(qkv_suffix)]
            for name, part in zip(("to_q", "to_k", "to_v"), _split_head_interleaved_qkv(value)):
                suffix = ".weight" if qkv_suffix.endswith("weight") else ".bias"
                out[f"{base}.attn.{name}{suffix}"] = part
            continue
        key2 = _VAE_ENC_DS_RE.sub(r"encoder.down_blocks.\1.downsamplers.0.conv.", key)
        key2 = _VAE_ENC_DOWN_RE.sub(r"encoder.down_blocks.\1.resnets.\2.", key2)
        key2 = key2.replace("nin_shortcut.", "conv_shortcut.")
        key2 = key2.replace("decoder.x_embedder.", "decoder.proj_in.", 1)
        key2 = key2.replace(".attn.to_out.", ".attn.to_out.0.")
        if key2.endswith((".ff.w1.weight", ".ff.w1.bias")):
            # [gate|up] → [up|gate](diffusers GEGLU chunk 约定)。
            if value.dim() == 2:
                value = _swap_swiglu_halves(value)
            else:
                half = value.shape[0] // 2
                value = torch.cat([value[half:], value[:half]], dim=0)
            suffix = ".weight" if key2.endswith(".weight") else ".bias"
            key2 = key2[: -len(".ff.w1" + suffix)] + ".ff.net.0.proj" + suffix
        elif key2.endswith(".ff.w2.weight") or key2.endswith(".ff.w2.bias"):
            suffix = ".weight" if key2.endswith(".weight") else ".bias"
            key2 = key2[: -len(".ff.w2" + suffix)] + ".ff.net.2" + suffix
        out[key2] = value
    return out, (latents_mean, latents_std)


def convert_h3_audio_vae_comfy_state_dict(
    sd: dict, weight_norm_bases: set[str]
) -> tuple[dict, tuple[tuple[float, ...], tuple[float, ...]]]:
    """comfy 生产单文件音频 VAE → diffusers ``AutoencoderKLMiniMaxH3Audio`` state_dict。

    仅差 weight_norm 参数化形态:comfy 把 ``weight_g/weight_v`` 物化成普通 ``weight``(g·v/‖v‖),
    此处逆向分解回 ``weight_g = ‖W‖``、``weight_v = W``(精确恒等,无精度损失)。
    """
    latents_mean = tuple(float(x) for x in sd["latents_mean"].float())
    latents_std = tuple(float(x) for x in sd["latents_std"].float())
    out: dict = {}
    for key, value in sd.items():
        if key in ("latents_mean", "latents_std"):
            continue
        if key.endswith(".weight") and key in weight_norm_bases:
            out[key + "_g"] = value.norm(dim=tuple(range(1, value.dim())), keepdim=True).contiguous()
            out[key + "_v"] = value
        else:
            out[key] = value
    return out, (latents_mean, latents_std)


# ───────────────────────────── H3 TE ─────────────────────────────


def _rename_h3_text_key(key: str) -> str:
    """单文件 Qwen3-VL TE checkpoint 键 → HF ``Qwen3VLForConditionalGeneration`` 键。"""
    if key.startswith("visual."):
        return f"model.{key}"
    if key.startswith("model.layers."):
        return key.replace("model.layers.", "model.language_model.layers.", 1)
    if key.startswith("layers."):
        return f"model.language_model.{key}"
    if key.startswith("model.embed_tokens."):
        return key.replace("model.embed_tokens.", "model.language_model.embed_tokens.", 1)
    if key.startswith("embed_tokens."):
        return f"model.language_model.{key}"
    return key


def detect_h3_te_quant_format(checkpoint_path: str) -> str:
    """探测单文件 TE checkpoint 的权重量化格式(只读 safetensors header 键名,零数据读取)。

    返回 ``"nvfp4"`` / ``"int8_tensorwise"`` / ``"none"``。
    """
    with safetensors.safe_open(checkpoint_path, framework="pt", device="cpu") as f:
        keys = f.keys()
    if any(k.endswith(".weight_scale_2") for k in keys):
        return "nvfp4"
    if any(k.endswith(".comfy_quant") for k in keys):
        return "int8_tensorwise"
    return "none"


def convert_h3_text_state_dict(
    sd: dict, *, dtype: torch.dtype = torch.bfloat16, dequant_device: str | None = None
) -> dict:
    """Convert 单文件 Qwen3-VL text encoder keys to HF keys（int8 反量化）。"""
    out: dict = {}
    for key, value in list(sd.items()):
        if key.endswith(".weight_scale") or key.endswith(".comfy_quant"):
            continue
        if key.endswith(".weight"):
            base = key[: -len(".weight")]
            meta = sd.get(f"{base}.comfy_quant")
            scale = sd.get(f"{base}.weight_scale")
            if meta is not None and scale is not None:
                value = dequantize_int8_convrot(value, scale, meta, dtype=dtype, dequant_device=dequant_device)
            elif key.startswith(("visual.", "model.visual.")):
                # vision tower 未量化(全 bf16),bf16 运行。
                pass
            else:
                value = value.to(dtype)
        out[_rename_h3_text_key(key)] = value
    return out


def _resolve_te_config_dir(checkpoint_path: str, config_dir: str | None) -> str:
    root = os.path.dirname(os.path.dirname(checkpoint_path))
    cfg_dir = config_dir or os.path.join(root, "text_encoder_hf")
    if not os.path.isdir(cfg_dir):
        raise ValueError(
            f"H3 TE 单文件的 HF config 目录不存在: {cfg_dir} (checkpoint={checkpoint_path})。"
            "TE 单文件要么位于发行布局 <root>/text_encoders/ 下(root 含 text_encoder_hf/),"
            "要么由加载方显式给 config_dir。"
        )
    return cfg_dir


def load_h3_text_encoder_single_file(
    checkpoint_path: str,
    model_cls,
    *,
    dtype: torch.dtype,
    num_hidden_layers: int,
    prepare_model: Callable[[torch.nn.Module], None] | None = None,
    config_dir: str | None = None,
) -> torch.nn.Module:
    """单文件 int8 convrot TE checkpoint → 空构建 → 权重转换加载(物化)。

    ``prepare_model`` 在 ``load_state_dict`` 之前回调——借此把不经前向的 norm/lm_head 换
    Identity,避免为其反量化/分配权重。
    """
    cfg_dir = _resolve_te_config_dir(checkpoint_path, config_dir)
    config = AutoConfig.from_pretrained(cfg_dir)
    config.text_config.num_hidden_layers = num_hidden_layers
    with init_empty_weights():
        model = model_cls._from_config(config)
    if prepare_model is not None:
        prepare_model(model)
    sd = safetensors.torch.load_file(checkpoint_path, device="cpu")
    converted = convert_h3_text_state_dict(
        sd, dtype=dtype, dequant_device="cuda" if torch.cuda.is_available() else None
    )
    model.load_state_dict(converted, assign=True, strict=False)
    return model


def load_h3_text_encoder_single_file_nvfp4(
    checkpoint_path: str,
    model_cls,
    *,
    dtype: torch.dtype,
    num_hidden_layers: int,
    prepare_model: Callable[[torch.nn.Module], None] | None = None,
    weight_device: str | torch.device | None = None,
    config_dir: str | None = None,
) -> torch.nn.Module:
    """单文件 nvfp4 TE checkpoint → 空构建 → 量化层以 ``Nvfp4Linear`` 常驻量化态加载。

    量化层**不**反量化物化成 bf16(≈51.5G),而是包装成 ``Nvfp4Linear``(量化态共 ≈15.7G),
    forward 内逐层反量化。读取走 safetensors mmap + 逐层 get_tensor。
    """
    cfg_dir = _resolve_te_config_dir(checkpoint_path, config_dir)
    config = AutoConfig.from_pretrained(cfg_dir)
    config.text_config.num_hidden_layers = num_hidden_layers
    with init_empty_weights():
        model = model_cls._from_config(config)
    if prepare_model is not None:
        prepare_model(model)

    dequant_device = "cuda" if torch.cuda.is_available() else None
    plain_sd: dict = {}
    n_nvfp4 = 0
    with safetensors.safe_open(checkpoint_path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        # nvfp4 量化层判据:携带 weight_scale_2(fp32 per-tensor global scale,int8 无此键)。
        quant_bases = {k[: -len(".weight_scale_2")] for k in keys if k.endswith(".weight_scale_2")}

        def _belongs_to_quant(key: str) -> bool:
            for suffix in (".weight", ".bias"):
                if key.endswith(suffix):
                    return key[: -len(suffix)] in quant_bases
            return False

        # 1) nvfp4 量化层:逐层读 → 建 Nvfp4Linear → 替换原 nn.Linear(可选即上卡)。
        for base in sorted(quant_bases):
            module = Nvfp4Linear(
                f.get_tensor(f"{base}.weight"),
                f.get_tensor(f"{base}.weight_scale"),
                f.get_tensor(f"{base}.weight_scale_2"),
                pre_quant_scale=(
                    f.get_tensor(f"{base}.pre_quant_scale") if f"{base}.pre_quant_scale" in keys else None
                ),
                bias=f.get_tensor(f"{base}.bias") if f"{base}.bias" in keys else None,
                compute_dtype=dtype,
            )
            if weight_device is not None:
                module = module.to(weight_device)
            _set_submodule(model, _rename_h3_text_key(base), module)
            n_nvfp4 += 1

        # 2) 非量化层:vision 塔 bf16 原样 / embed_tokens int8 物化 / 其余 cast,走 load_state_dict。
        for key in keys:
            if key.endswith((".comfy_quant", ".weight_scale", ".weight_scale_2", ".pre_quant_scale")):
                continue
            if _belongs_to_quant(key):
                continue
            value = f.get_tensor(key)
            base = key[: -len(".weight")] if key.endswith(".weight") else None
            if base is not None and f"{base}.comfy_quant" in keys and f"{base}.weight_scale" in keys:
                value = dequantize_int8_convrot(
                    value,
                    f.get_tensor(f"{base}.weight_scale"),
                    f.get_tensor(f"{base}.comfy_quant"),
                    dtype=dtype,
                    dequant_device=dequant_device,
                )
            elif base is not None and not key.startswith(("visual.", "model.visual.")):
                value = value.to(dtype)
            plain_sd[_rename_h3_text_key(key)] = value

    load_result = model.load_state_dict(plain_sd, strict=False, assign=True)
    quant_prefixes = tuple(f"{_rename_h3_text_key(b)}." for b in quant_bases)
    real_missing = [k for k in load_result.missing_keys if not k.startswith(quant_prefixes)]
    if real_missing:
        raise RuntimeError(f"nvfp4 TE 加载缺失 {len(real_missing)} 个非量化参数(前 10): {real_missing[:10]}")
    if load_result.unexpected_keys:
        log.warning(
            f"nvfp4 TE 加载 unexpected keys {len(load_result.unexpected_keys)} 个: {load_result.unexpected_keys[:10]}"
        )
    log.info(
        f"MiniMax-H3 TE(nvfp4 单文件): {n_nvfp4} 层 Nvfp4Linear 常驻量化态, "
        f"plain 键 {len(plain_sd)} 个, weight_device={weight_device}"
    )
    return model


def patch_h3_te_conditioning() -> None:
    """放宽 diffusers 对 H3 TE 的层数校验（monkey patch，不改 diffusers 源文件）。

    H3 条件 = Qwen3-VL 第 50 层 **pre-norm** 残差。ComfyUI 发行的 TE 单文件只含前 50 层,
    装配时把 final norm 换 Identity,使 ``hidden_states[50]``(末项)= pre-norm 残差(与全量逐位一致)。
    而 diffusers 的 ``get_qwen3vl_prompt_embeds`` 要求 ``num_layers > 50``(假设恰 50 层的末项是
    post-norm)。本 patch 仅在 final norm 已是 Identity 的前提下,把 ``num_hidden_layers`` 临时
    虚报为 51 以绕过该校验——forward 遍历的是实际 50 层,config 仅用于校验,不影响计算。
    若 final norm 非 Identity(未按 H3 语义裁剪),保持原校验报错。
    """
    import diffusers.modular_pipelines.minimax_h3.encoders as _enc

    if getattr(_enc.get_qwen3vl_prompt_embeds, "_comfy_patched", False):
        return
    _orig = _enc.get_qwen3vl_prompt_embeds

    def _wrapped(text_encoder, processor, token_ids, *args, **kw):
        tc = text_encoder.config.text_config
        n = tc.num_hidden_layers
        is_identity_norm = isinstance(getattr(text_encoder.model.language_model, "norm", None), torch.nn.Identity)
        if n <= 50 and is_identity_norm:
            tc.num_hidden_layers = 51
        try:
            return _orig(text_encoder, processor, token_ids, *args, **kw)
        finally:
            tc.num_hidden_layers = n

    _wrapped._comfy_patched = True
    _enc.get_qwen3vl_prompt_embeds = _wrapped


def load_h3_turbo_lora(lora_path, model, *, strength: float = 1.0, out_dtype: torch.dtype = torch.bfloat16) -> int:
    """把 ComfyUI turbo LoRA（lora_A=down / lora_B=up / alpha）以低秩旁路挂到 H3 DiT 的量化层。

    对齐 ComfyUI 运行时挂载语义：量化底模不动，低秩项经 ``Int8ConvRotLinear.add_lora_bypass``
    精确追加——避免"反量化→加Δ→重量化"融合把 turbo LoRA 增量（少步采样跟随 prompt 的来源）
    两级舍入毁掉。scale = strength × alpha/rank。
    """
    sd = safetensors.torch.load_file(lora_path, device="cpu")
    groups: dict[str, dict] = {}
    for key, val in sd.items():
        m = re.match(r"diffusion_model\.(.+)\.(lora_A|lora_B|alpha)(?:\.weight)?$", key)
        if m:
            groups.setdefault(m.group(1), {})[m.group(2)] = val
    n = 0
    for base, parts in groups.items():
        down, up, alpha = parts.get("lora_A"), parts.get("lora_B"), parts.get("alpha")
        if down is None or up is None:
            continue
        # _rewrite_dit_prefix 的替换规则针对带 .weight/.bias 后缀的 key(如 ".attn.out_proj."),
        # 而 LoRA base 是裸模块路径(无末点),补 ".weight" 再映射、随后去掉,确保 out_proj→to_out.0 等生效。
        target = _rewrite_dit_prefix(base + ".weight")
        if target is None:
            continue
        target = target[: -len(".weight")]
        mod = model
        for p in target.split("."):
            mod = mod[int(p)] if p.isdigit() else getattr(mod, p)
        if not isinstance(mod, Int8ConvRotLinear):
            continue
        rank = down.shape[0]
        a = float(alpha.item()) if alpha is not None else float(rank)
        if target.endswith(".ff.net.0.proj"):
            # 基础 fc1 已从 ComfyUI 的 [gate|up] 换为 diffusers 的 [up|gate]，ΔW 的行序必须同步交换。
            up = _swap_swiglu_halves(up)
        mod.add_lora_bypass(down.to(out_dtype), up.to(out_dtype), strength * (a / rank))
        n += 1
    log.info(f"turbo LoRA: {n} 层挂载低秩旁路 (strength={strength})")
    return n
