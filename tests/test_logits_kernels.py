"""The Triton kernels after the LM head (``simpleloop/kernels/logits.py``) against PyTorch, bit for bit."""

import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
@pytest.mark.parametrize("cap", [30.0, 15.0, 50.0, 7.3])
def test_softcap_every_bf16_value(cap):
    """Every one of the 65,536 bf16 values through the fused softcap and through PyTorch's
    ``tanh(x[:, :v].float() / cap) * cap``: the same fp32 bits (NaN where PyTorch has NaN). The values sit in a
    padded [rows, 201024] tensor read through its first 200058 columns, Inkling 2 Mini's LM head (30.0 its cap)."""
    pytest.importorskip("triton")
    from simpleloop.kernels.logits import softcap_logits

    v, vp = 200058, 201024
    every = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    x = torch.empty(1, vp, dtype=torch.bfloat16).fill_(1.0)
    x[0, :65536] = every
    x[0, 65536 : 2 * 65536] = every.flip(0)
    x[0, v - 1000 : v] = every[30000:31000]
    x = x.cuda()
    for rows in (x, x.expand(3, vp).contiguous(), torch.cat([x[:, 7:], x[:, :7]], 1)):
        ref = torch.tanh(rows[:, :v].float() / cap) * cap
        got = softcap_logits(rows, v, cap)
        assert got.shape == ref.shape and got.dtype == torch.float32 and got.is_contiguous()
        nan = torch.isnan(ref)
        assert torch.equal(nan, torch.isnan(got))
        assert torch.equal(ref.view(torch.int32)[~nan], got.view(torch.int32)[~nan])
    assert softcap_logits(x[:0], v, cap).shape == (0, v)


@cuda
@pytest.mark.parametrize("v", [1, 7, 1000, 1024, 151936, 200058])
def test_argmax_rows_as_torch(v):
    """``argmax_rows`` against ``torch.argmax``: random rows, ties at the maximum (the lowest column), -0.0 against
    0.0, NaN (the lowest NaN column), all -inf, rows of a wider tensor; 1 to 257 rows."""
    pytest.importorskip("triton")
    from simpleloop.kernels.logits import argmax_rows

    g = torch.Generator().manual_seed(v)
    for n in (1, 2, 3, 16, 64, 257):
        x = torch.randn(n, v, generator=g)
        if v > 1:
            r = torch.randint(0, v, (n, 3), generator=g)
            for i in range(0, n, 3):  # the maximum twice or three times
                x[i, r[i]] = x[i].max() + 1.0
            for i in range(1, n, 5):  # bf16 values: many ties
                x[i] = x[i].bfloat16().float()
            if n > 4:
                x[2] = 0.0
                x[2, r[2, 0]] = -0.0
                x[3] = -0.0
                x[3, r[3, 1]] = 0.0
                x[4] = float("-inf")
        if n > 6 and v > 1:
            x[5, r[5, 1]] = float("nan")
            x[5, r[5, 2]] = float("nan")
            x[6, r[6, 0]] = float("inf")
        x = x.cuda()
        assert torch.equal(argmax_rows(x), x.argmax(-1)), (n, v)
        xb = x.bfloat16()  # (the decode steps' logits: each value compared as its exact widening)
        assert torch.equal(argmax_rows(xb), xb.float().argmax(-1)), (n, v)
        wide = torch.zeros(n, v + 37, device="cuda")
        wide[:, 5 : 5 + v] = x
        assert torch.equal(argmax_rows(wide[:, 5 : 5 + v]), x.argmax(-1)), (n, v)
    assert argmax_rows(torch.zeros(0, v, device="cuda")).shape == (0,)


@cuda
def test_sampler_greedy_uses_kernel(monkeypatch):
    """The sampler's greedy choice through the kernel and through ``torch.argmax``: the same ids."""
    pytest.importorskip("triton")
    from simpleloop.kernels import logits as LG
    from simpleloop.layers import sampler as S

    logits = torch.randn(9, 200058, device="cuda").bfloat16().float()
    monkeypatch.setattr(LG, "ARCHS", (torch.cuda.get_device_capability()[0],))  # (any GPU the test runs on)
    LG._arch_ok.cache_clear()
    try:
        calls = []
        kernel = LG.argmax_rows
        monkeypatch.setattr(LG, "argmax_rows", lambda x: calls.append(1) or kernel(x))
        monkeypatch.setattr(LG, "ON", False)
        ref = S._argmax(logits)
        assert not calls
        monkeypatch.setattr(LG, "ON", True)
        assert torch.equal(S._argmax(logits), ref) and len(calls) == 1  # grad mode on, as the scheduler samples
        with torch.inference_mode():
            assert torch.equal(S._argmax(logits), ref) and len(calls) == 2
    finally:
        LG._arch_ok.cache_clear()


@cuda
def test_argmax_warm_up_covers_every_row_count():
    """``warm_up_argmax`` compiles (without launching) every binary ``argmax_rows`` takes for rows of v columns, so
    the sampler's batches of any size compile nothing afterwards (the engine runs it at the end of its start-up)."""
    pytest.importorskip("triton")
    from simpleloop.kernels import logits as LG

    def compiled():
        return sum(len(c[0]) for k in (LG._argmax_part_kernel, LG._argmax_final_kernel) for c in k.device_caches.values())

    v = 200058
    configs = LG.warm_up_argmax(torch.device("cuda", torch.cuda.current_device()), v)
    before = compiled()
    assert configs >= 3
    for rows in (1, 2, 5, 7, 16, 19, 37, 64, 74, 77, 100, 148, 200, 256, 1300):
        x = torch.randn(rows, v, device="cuda")
        assert torch.equal(LG.argmax_rows(x), x.argmax(-1)), rows
        xb = x.bfloat16()
        assert torch.equal(LG.argmax_rows(xb), xb.float().argmax(-1)), rows
    assert compiled() == before


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_sampler_takes_bf16_decode_logits(device):
    """A decode step's logits in the LM head's bf16 (``ModelRunner.forward``'s ``raw_logits``): the sampler gives the
    ids, log-probabilities and samples of their float32 widening; a greedy batch without log-probabilities takes the
    greedy choice of the bf16 values (on CUDA without a float32 copy)."""
    from types import SimpleNamespace as NS

    from simpleloop.layers.sampler import Sampler, SamplingBatchInfo

    v = 151936 if device == "cuda" else 3000
    g = torch.Generator().manual_seed(3)
    lb = (torch.randn(37, v, generator=g) * 3).bfloat16().to(device)
    lb[1, 7] = lb[1, 9] = lb[1].float().max() + 1  # a tie: the lower column
    greedy = NS(temperature=0.0, top_p=1.0, top_k=-1, min_p=0.0, return_logprob=False)
    sample = NS(temperature=0.8, top_p=1.0, top_k=-1, min_p=0.0, return_logprob=False)
    filt = NS(temperature=0.7, top_p=0.9, top_k=50, min_p=0.0, return_logprob=True)
    for params in ([greedy] * 37, [NS(**{**vars(greedy), "return_logprob": True})] * 37, [greedy, sample] * 18 + [greedy],
                   [filt, greedy] * 18 + [sample]):
        info = SamplingBatchInfo.from_params(params, v, device)
        ids_b, lps_b = Sampler(5, device).sample(lb, info)
        ids_f, lps_f = Sampler(5, device).sample(lb.float(), info)
        assert torch.equal(ids_b, ids_f) and torch.equal(lps_b.view(torch.int32), lps_f.view(torch.int32))
    assert ids_b.dtype == torch.int64 and lps_b.dtype == torch.float32
