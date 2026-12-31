"""FP8 Ulysses 与原 BF16 交换的数值和布局等价验证。"""

from types import SimpleNamespace

import pytest
import torch

pytestmark = [pytest.mark.multi_gpu, pytest.mark.nvidia]


def _exchange(tensor):
    output = torch.empty_like(tensor)
    torch.distributed.all_to_all_single(output, tensor)
    return output


def _assert_quantized_close(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == torch.bfloat16
    relative_l2 = ((actual.float() - expected.float()).norm() / expected.float().norm()).item()
    assert relative_l2 < 0.05, f"relative L2={relative_l2}"


def _configure_usp(world_size):
    import torch.distributed as dist

    from xfuser.model_executor.layers import usp

    usp.PROCESS_GROUP = SimpleNamespace(ULYSSES_PG=dist.group.WORLD)
    usp.get_ulysses_parallel_group = lambda: dist.group.WORLD
    usp.get_ulysses_parallel_world_size = lambda: world_size
    return usp


def _run_worker(rank, world_size, init_method, case):
    from datetime import timedelta

    import torch
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", rank=rank, world_size=world_size, init_method=init_method, timeout=timedelta(seconds=60)
    )
    try:
        from xfuser.model_executor.layers import fp8_a2a

        generator = torch.Generator(device=device).manual_seed(100 + rank)
        if case == "legacy":
            tensor = torch.randn(8, 2, 4, 128, generator=generator, device=device, dtype=torch.bfloat16)
            expected = _exchange(tensor.flatten().contiguous()).view(tensor.shape)
            actual = fp8_a2a.fp8_all_to_all_single(tensor, dist.group.WORLD)
            _assert_quantized_close(actual, expected)
            return

        usp = _configure_usp(world_size)
        if case == "combined":
            batch, heads, sequence, head_dim = 2, 4, 3, 128
            qkv = torch.randn(
                3, batch, sequence, heads, head_dim, generator=generator, device=device, dtype=torch.bfloat16
            )
            query, key, value = (tensor.transpose(1, 2) for tensor in qkv.unbind())
            assert not query.is_contiguous()
            packed = torch.stack((query, key, value)).view(
                3, batch, world_size, heads // world_size, sequence, head_dim
            )
            packed = packed.permute(2, 0, 1, 3, 4, 5).contiguous()
            received = _exchange(packed)
            expected = received.permute(1, 2, 3, 0, 4, 5).reshape(
                3, batch, heads // world_size, world_size * sequence, head_dim
            )

            direct = fp8_a2a.fp8_combined_qkv_all_to_all(query, key, value, dist.group.WORLD)
            usp._FP8_COMM = True
            routed = usp._combined_qkv_all_to_all(query, key, value)
            for expected_tensor, direct_tensor, routed_tensor in zip(expected, direct, routed):
                _assert_quantized_close(direct_tensor, expected_tensor)
                _assert_quantized_close(routed_tensor, expected_tensor)

            extra = torch.randn_like(query)
            extra_packed = torch.stack((query, key, value, extra)).view(
                4, batch, world_size, heads // world_size, sequence, head_dim
            )
            extra_packed = extra_packed.permute(2, 0, 1, 3, 4, 5).contiguous()
            extra_expected = (
                _exchange(extra_packed)
                .permute(1, 2, 3, 0, 4, 5)
                .reshape(4, batch, heads // world_size, world_size * sequence, head_dim)
            )
            extra_actual = usp._combined_qkv_all_to_all(query, key, value, extra)
            for actual_tensor, expected_tensor in zip(extra_actual, extra_expected):
                _assert_quantized_close(actual_tensor, expected_tensor)

            usp._FP8_COMM = False
            bf16_actual = usp._combined_qkv_all_to_all(query, key, value)
            assert all(torch.equal(actual, expected) for actual, expected in zip(bf16_actual, expected))
            return

        batch, heads, sequence, head_dim = 2, 2, 6, 128
        tensor = torch.randn(
            batch, sequence, heads, head_dim, generator=generator, device=device, dtype=torch.bfloat16
        ).transpose(1, 2)
        assert not tensor.is_contiguous()
        packed = tensor.permute(2, 0, 1, 3).contiguous()
        received = _exchange(packed)
        expected = received.reshape(world_size, sequence // world_size, batch, heads, head_dim)
        expected = expected.permute(2, 0, 3, 1, 4).reshape(batch, world_size * heads, sequence // world_size, head_dim)

        direct = fp8_a2a.fp8_output_all_to_all(tensor, dist.group.WORLD)
        _assert_quantized_close(direct, expected)
        usp._FP8_COMM = True
        _assert_quantized_close(usp._ft_c_output_all_to_all(tensor), expected)
        usp._FP8_COMM = False
        assert torch.equal(usp._ft_c_output_all_to_all(tensor), expected)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("case", ["legacy", "combined", "output"])
def test_fp8_a2a_matches_bf16_layout(case, accelerator_ranks):
    accelerator_ranks(_run_worker, world_size=2, init_filename=f"fp8-a2a-{case}", args=(case,), timeout=300)
