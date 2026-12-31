"""FP8 Ring 通信路由、量化缓冲区的多跳转发与 LSE 合并测试。"""

import pytest
import torch

pytest.importorskip("triton")

from xfuser.model_executor.layers import fp8_ring, usp


def _attention_with_lse(query, key, value):
    query = query.float()
    key = key.float()
    value = value.float()
    scores = query @ key.transpose(-1, -2) * query.shape[-1] ** -0.5
    return torch.softmax(scores, dim=-1) @ value, torch.logsumexp(scores, dim=-1)


def test_fp8_ring_forwards_received_payload_without_requantizing(monkeypatch):
    world_size = 3
    generator = torch.Generator().manual_seed(7)
    query = torch.randn(1, 1, 2, 4, generator=generator, dtype=torch.bfloat16)
    sources = [
        (
            torch.randn(1, 1, 2, 4, generator=generator, dtype=torch.bfloat16),
            torch.randn(1, 1, 2, 4, generator=generator, dtype=torch.bfloat16),
        )
        for _ in range(world_size)
    ]
    quant_calls = []
    dequant_sources = []
    seen_sources = []
    sent_ids = []
    communication_dtypes = []

    def fake_quant(key, value):
        quant_calls.append((key, value))
        data = torch.zeros(2 * key.numel() // key.shape[-1], key.shape[-1], dtype=torch.float8_e4m3fn)
        data.view(torch.uint8).fill_(0)
        scales = torch.zeros(2 * key.numel() // key.shape[-1], dtype=torch.uint16)
        return data, scales

    def fake_dequant(data, scales, shape):
        source = int(data.view(torch.uint8).flatten()[0].item())
        dequant_sources.append(source)
        return sources[source]

    class _RingComm:
        world_size = 3
        rank = 0

        def __init__(self, group):
            self.calls = 0

        def send_recv(self, to_send):
            communication_dtypes.append(to_send.dtype)
            if self.calls % 2 == 0:
                sent_ids.append(int(to_send[0].item()))
                source = (2, 1)[self.calls // 2]
                received = torch.full_like(to_send, source)
            else:
                received = torch.zeros_like(to_send)
            self.calls += 1
            return received

        def commit(self):
            pass

        def wait(self):
            pass

    def attention_function(q, k, v, **kwargs):
        seen_sources.append(next(index for index, (key, _) in enumerate(sources) if torch.equal(k, key)))
        return _attention_with_lse(q, k, v)

    monkeypatch.setattr(fp8_ring, "_quant_kv", fake_quant)
    monkeypatch.setattr(fp8_ring, "_dequant_kv", fake_dequant)
    monkeypatch.setattr(fp8_ring, "_new_ring_comm", lambda group: _RingComm(group))
    monkeypatch.setattr(fp8_ring, "_logged_enabled", True)

    actual = fp8_ring.fp8_ring_attention(
        attention_function,
        object(),
        query,
        sources[0][0],
        sources[0][1],
    )

    full_key = torch.cat([sources[index][0] for index in (0, 2, 1)], dim=2)
    full_value = torch.cat([sources[index][1] for index in (0, 2, 1)], dim=2)
    expected, _ = _attention_with_lse(query, full_key, full_value)
    torch.testing.assert_close(actual.float(), expected, rtol=2e-3, atol=2e-3)
    assert len(quant_calls) == 1
    assert sent_ids == [0, 2]
    assert dequant_sources == [2, 1]
    assert seen_sources == [0, 2, 1]
    assert communication_dtypes and set(communication_dtypes) == {torch.uint8}


def test_ring_router_requires_explicit_fp8_opt_in(monkeypatch):
    sentinel = torch.tensor([1.0])
    calls = []

    def fake_fp8_ring(*args, **kwargs):
        calls.append((args, kwargs))
        return sentinel

    monkeypatch.setattr(fp8_ring, "fp8_ring_attention", fake_fp8_ring)
    monkeypatch.setattr(usp, "get_ring_parallel_group", lambda: "ring-group")
    query = torch.empty(1, 1, 1, 4, dtype=torch.bfloat16)

    actual = usp.ring_attn(object(), query, query, query, use_fp8_comm=True)

    assert actual is sentinel
    assert len(calls) == 1
    assert calls[0][0][1] == "ring-group"
