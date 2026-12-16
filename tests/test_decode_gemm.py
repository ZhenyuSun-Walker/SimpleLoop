"""The Triton decode GEMM with cuBLAS's bits (``kernels/decode_gemm.py``), on compute capability 9 (H200: where its
table lists shapes, and where its products were compared with cuBLAS's default): every listed configuration gives
cuBLAS's bits, eagerly, again (the split-K counters reset themselves) and inside a CUDA graph behind a PDL kernel;
``gemm.linear`` takes it for a listed shape only after its first product equals cuBLAS's, never one with other bits,
and not a split-K one where the device's streams overlap."""

import pytest
import torch
import torch.nn.functional as F

from simpleloop.kernels import has_triton

triton = pytest.importorskip("triton")
tl = triton.language
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and has_triton() and torch.cuda.get_device_capability()[0] == 9),
    reason="compute capability 9 only")


@triton.jit
def _double_kernel(H, X, N, BLOCK: tl.constexpr):
    """X = 2 H (exact in bf16), a PDL kernel: waits for its predecessor, then lets its dependent launch."""
    gdc_wait()
    gdc_launch_dependents()
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    tl.store(X + offs, tl.load(H + offs, mask=mask) * 2, mask=mask)


def _double(h, x):
    _double_kernel[(triton.cdiv(h.numel(), 1024),)](h, x, h.numel(), BLOCK=1024, launch_pdl=True)
    return x


def _listed():
    from simpleloop.kernels import decode_gemm

    return sorted(decode_gemm.TABLE.get(torch.cuda.get_device_name(0), {}).items())


def _capture(fn):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        out = fn()
    return g, out


def test_listed_configurations_give_cublas_bits():
    from simpleloop.kernels import decode_gemm

    listed = _listed()
    if not listed:
        pytest.skip("no listed shapes for this GPU")
    gen = torch.Generator(device="cuda").manual_seed(0)
    with torch.no_grad():
        for (m, n, k), cfg in listed:
            w = (torch.randn(n, k, device="cuda", generator=gen) * 0.02).bfloat16()
            h = torch.randn(m, k, device="cuda", generator=gen).bfloat16()
            x = torch.empty_like(h)
            ref = F.linear(h * 2, w)
            for _ in range(2):  # (twice: a split-K configuration's counters must have reset themselves)
                assert torch.equal(decode_gemm.run(h * 2, w, cfg), ref), (m, n, k, cfg)

            def step():  # (a PDL Triton kernel writes the input, as a decode step's norm / SiLU does)
                return decode_gemm.run(_double(h, x), w, cfg)

            g, out = _capture(step)
            for _ in range(2):
                out.zero_()
                g.replay()
                torch.cuda.synchronize()
                assert torch.equal(out, ref), (m, n, k, cfg, "graph")
            del w, h, x, ref, g, out
    torch.cuda.empty_cache()


def _shape(split: int):
    for (m, n, k), cfg in _listed():
        if m > 32 and (cfg[4] > 1) == (split > 1):
            return (m, n, k), cfg
    pytest.skip("no listed shape of that kind above 32 rows")


@pytest.mark.parametrize("split", [1, 2])
def test_linear_takes_a_listed_configuration_after_its_first_product(monkeypatch, split):
    """Above 32 rows (H200's decode branch, no per-shape timing): the first product, with an all-zero input as at the
    warm-up before a capture, decides on a seeded random one; the configuration then runs inside the graph."""
    from simpleloop.kernels import decode_gemm, gemm

    (m, n, k), cfg = _shape(split)
    monkeypatch.setattr(decode_gemm, "_TAKEN", {})
    calls = []
    real = decode_gemm.run

    def counted(x, w, c, out=None):
        calls.append(c)
        return real(x, w, c, out)

    monkeypatch.setattr(decode_gemm, "run", counted)
    gen = torch.Generator(device="cuda").manual_seed(split)
    w = (torch.randn(n, k, device="cuda", generator=gen) * 0.02).bfloat16()
    x = torch.zeros(m, k, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        assert torch.equal(gemm.linear(x, w), torch.zeros(m, n, device="cuda", dtype=torch.bfloat16))
        assert decode_gemm._TAKEN[(0, m, n, k)] == cfg
        x.copy_(torch.randn(m, k, device="cuda", generator=gen))
        ref = F.linear(x, w)
        n_calls = len(calls)
        g, out = _capture(lambda: gemm.linear(x, w))
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, ref) and len(calls) == n_calls + 2  # (the eager call before the capture, the capture)


def test_linear_refuses_a_configuration_with_other_bits(monkeypatch):
    """A split-K shape listed without its split (other bits than cuBLAS's default): cuBLAS's default runs."""
    from simpleloop.kernels import decode_gemm, gemm

    (m, n, k), cfg = _shape(2)
    wrong = cfg[:4] + (1,) + cfg[5:]
    monkeypatch.setattr(decode_gemm, "_TAKEN", {})
    monkeypatch.setitem(decode_gemm.TABLE, torch.cuda.get_device_name(0), {(m, n, k): wrong})
    gen = torch.Generator(device="cuda").manual_seed(3)
    w = (torch.randn(n, k, device="cuda", generator=gen) * 0.02).bfloat16()
    x = torch.randn(m, k, device="cuda", generator=gen).bfloat16()
    assert not torch.equal(decode_gemm.run(x, w, wrong), F.linear(x, w))
    with torch.no_grad():
        assert torch.equal(gemm.linear(x, w), F.linear(x, w))
    assert decode_gemm._TAKEN[(0, m, n, k)] is None


def test_split_configurations_are_not_used_where_streams_overlap(monkeypatch):
    from simpleloop.kernels import cublaslt, decode_gemm

    (m, n, k), cfg = _shape(2)
    monkeypatch.setattr(decode_gemm, "_TAKEN", {})
    gen = torch.Generator(device="cuda").manual_seed(4)
    w = (torch.randn(n, k, device="cuda", generator=gen) * 0.02).bfloat16()
    x = torch.randn(m, k, device="cuda", generator=gen).bfloat16()
    with torch.no_grad():
        assert decode_gemm.config(x, w) == cfg
        monkeypatch.setattr(cublaslt, "_OVERLAP", {0})
        assert decode_gemm.config(x, w) is None
