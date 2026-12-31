"""MiniMax-H3 Ulysses+Ring parity on four real devices, including trailing pad."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip(
    "diffusers.models.transformers.transformer_minimax_h3",
    reason="installed diffusers does not include MiniMax-H3",
)

pytestmark = [pytest.mark.multi_gpu, pytest.mark.nvidia]


def _tiny_config():
    return {
        "num_attention_heads": 4,
        "attention_head_dim": 16,
        "hidden_size": 32,
        "num_layers": 2,
        "num_refiner_layers": 1,
        "ffn_dim": 64,
        "in_channels": 4,
        "audio_in_channels": 6,
        "patch_size": (1, 2, 2),
        "text_dim": 8,
        "freq_dim": 8,
        "time_embed_hidden_dim": 32,
        "time_embed_dim": 16,
        "rope_freq_dim": 2,
    }


def _inputs(device):
    text_tokens, audio_tokens, video_tokens = 5, 12, 48
    sequence_length = text_tokens + audio_tokens + video_tokens
    text_indices = torch.arange(text_tokens)
    audio_indices = torch.arange(text_tokens, text_tokens + audio_tokens)
    video_indices = torch.arange(text_tokens + audio_tokens, sequence_length)
    token_tags = torch.empty(sequence_length, dtype=torch.long)
    token_tags[text_indices] = 1
    token_tags[audio_indices] = 2
    token_tags[video_indices] = 0
    timestep_indices = torch.zeros(sequence_length, dtype=torch.long)
    timestep_indices[audio_indices] = 1
    position_ids = torch.zeros(sequence_length, 3, dtype=torch.float32)
    position_ids[:, 0] = torch.arange(sequence_length, dtype=torch.float32)

    generator = torch.Generator().manual_seed(19)
    inputs = {
        "hidden_states": torch.randn(1, video_tokens, 16, generator=generator),
        "audio_hidden_states": torch.randn(1, audio_tokens, 6, generator=generator),
        "encoder_hidden_states": torch.randn(1, text_tokens, 8, generator=generator),
        "timestep": torch.tensor([0.7, 0.3]),
        "timestep_indices": timestep_indices,
        "token_tags": token_tags,
        "position_ids": position_ids,
        "video_indices": video_indices,
        "audio_indices": audio_indices,
        "text_indices": text_indices,
    }
    inputs = {name: value.to(device) for name, value in inputs.items()}
    return inputs


def _hybrid_worker(rank, world_size, init_method):
    from diffusers import MiniMaxH3Transformer3DModel

    from xfuser.config.args import xFuserArgs
    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.core.distributed import (
        get_runtime_state,
        init_distributed_environment,
        initialize_model_parallel,
        initialize_runtime_state,
    )
    from xfuser.model_executor.models.transformers.transformer_minimax_h3 import (
        xFuserMiniMaxH3Transformer3DWrapper,
    )

    torch.cuda.set_device(rank)
    init_distributed_environment(
        rank=rank,
        world_size=world_size,
        local_rank=rank,
        distributed_init_method=init_method,
    )
    initialize_model_parallel(ulysses_degree=2, ring_degree=2)
    engine_config, _ = xFuserArgs(
        attention_backend="SDPA_EFFICIENT",
        ulysses_degree=2,
        ring_degree=2,
    ).create_config()

    torch.manual_seed(0)
    reference = MiniMaxH3Transformer3DModel(**_tiny_config()).eval()
    parallel = xFuserMiniMaxH3Transformer3DWrapper(
        **_tiny_config(),
        attention_backend=AttentionBackendType.SDPA_EFFICIENT,
    ).eval()
    parallel.load_state_dict(reference.state_dict())
    parallel.fuse_qkv_projections()
    initialize_runtime_state(SimpleNamespace(transformer=parallel), engine_config=engine_config)
    get_runtime_state().set_attention_backend("SDPA_EFFICIENT")

    device = torch.device("cuda", rank)
    # FP32 keeps the parity check sensitive to layout errors rather than BF16
    # rounding differences from the ring's reduction order.
    reference = reference.to(device=device)
    parallel = parallel.to(device=device)
    inputs = _inputs(device)
    assert inputs["position_ids"].shape[0] == 65

    with torch.no_grad():
        expected = reference(**inputs)
        actual = parallel(**inputs)

    torch.testing.assert_close(actual.sample, expected.sample, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(actual.audio_sample, expected.audio_sample, rtol=1e-4, atol=1e-4)


def test_hybrid_usp_matches_single_gpu_with_trailing_pad(accelerator_ranks):
    accelerator_ranks(
        _hybrid_worker,
        world_size=4,
        timeout=300,
        init_filename="minimax-h3-u2-r2",
    )
