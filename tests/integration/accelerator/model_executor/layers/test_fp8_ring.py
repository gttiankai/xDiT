"""FP8 Ring K/V 通信在真实双卡上的数值回归。"""

from datetime import timedelta

import pytest
import torch

pytestmark = [pytest.mark.multi_gpu, pytest.mark.nvidia]


def _attention_with_lse(query, key, value):
    query = query.float()
    key = key.float()
    value = value.float()
    scores = query @ key.transpose(-1, -2) * query.shape[-1] ** -0.5
    return torch.softmax(scores, dim=-1) @ value, torch.logsumexp(scores, dim=-1)


def _run_worker(rank, world_size, init_method):
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        rank=rank,
        world_size=world_size,
        init_method=init_method,
        timeout=timedelta(seconds=60),
    )
    try:
        from xfuser.model_executor.layers.fp8_ring import fp8_ring_attention

        device = torch.device("cuda", rank)
        generator = torch.Generator().manual_seed(19)
        query, key, value = (
            torch.randn(1, 2, 32, 64, generator=generator, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
            for _ in range(3)
        )

        def shard(tensor):
            return tensor.chunk(world_size, dim=2)[rank].contiguous()

        def attention_function(q, k, v, **kwargs):
            return _attention_with_lse(q, k, v)

        actual = fp8_ring_attention(
            attention_function,
            dist.group.WORLD,
            shard(query),
            shard(key),
            shard(value),
        )
        expected, _ = _attention_with_lse(shard(query), key, value)
        relative_l2 = ((actual.float() - expected).norm() / expected.norm()).item()
        assert actual.dtype == torch.bfloat16
        assert torch.isfinite(actual).all()
        assert relative_l2 < 0.05, f"relative L2={relative_l2}"
    finally:
        dist.destroy_process_group()


def test_fp8_ring_matches_full_attention(accelerator_ranks):
    accelerator_ranks(_run_worker, world_size=2, init_filename="fp8-ring", timeout=300)
