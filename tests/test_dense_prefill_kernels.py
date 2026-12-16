"""Prefill-size variants of Dory's kernels (compute capability 10, ``kernels/triton_ops.py``): the nGPT slerp, MLP
activation and gated norm launched with their loads after the PDL wait under a register cap (``NGPT_PREFILL_ROWS``),
and the rope + q / k norms + KV store over every head of a token tile (``ROPE_HEADS_FROM``). Each gives, row for row,
the bits of the launches a decode step makes (the variants run from a row count on, the decode launches below it: the
comparison is a whole forward's rows against the same rows computed a few at a time). And the prompt-sized GEMM
algorithms listed per row count (``kernels/gemm.BUCKET_ALGOS``), which keep cuBLAS's bits."""

import pytest
import torch

from simpleloop.kernels import has_triton

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and has_triton()), reason="needs CUDA and Triton")

EPS = 1e-6


def _sm100() -> bool:
    return torch.cuda.get_device_capability()[0] == 10


needs_sm100 = pytest.mark.skipif(not (torch.cuda.is_available() and _sm100()), reason="compute capability 10 only")


def _bits(t):
    return t.view(torch.int16)


def _small(fn, *xs, step=16):
    """``fn`` over the rows of ``xs`` in slices below the variants' row counts (the decode launches)."""
    return torch.cat([fn(*[x[i:i + step].contiguous() for x in xs]) for i in range(0, xs[0].shape[0], step)])


@needs_sm100
@pytest.mark.parametrize("rows", [2048, 2049, 8192 + 7])
@pytest.mark.parametrize("renorm", [False, True])
def test_slerp_prefill_launch_gives_the_decode_bits(rows, renorm):
    from simpleloop.kernels import triton_ops as T

    assert 0 < T.NGPT_PREFILL_ROWS <= 2048
    g = torch.Generator(device="cuda").manual_seed(rows + renorm)
    n = 2560
    a = torch.randn(rows, n, device="cuda", generator=g).bfloat16()
    b = (torch.randn(rows, n, device="cuda", generator=g) * 0.3).bfloat16()
    alpha = (torch.rand(n, device="cuda", generator=g) * 0.05).bfloat16()
    full = T.slerp_alpha(a, b, alpha, 2.8, EPS, renorm=renorm, a_ready=True)
    part = _small(lambda x, y: T.slerp_alpha(x, y, alpha, 2.8, EPS, renorm=renorm, a_ready=True), a, b)
    assert torch.equal(_bits(full), _bits(part))


@needs_sm100
@pytest.mark.parametrize("rows", [2048, 4099])
def test_ngpt_mlp_act_prefill_launch_gives_the_decode_bits(rows):
    from simpleloop.kernels import triton_ops as T

    g = torch.Generator(device="cuda").manual_seed(rows)
    n = 7168
    gu = torch.randn(rows, 2 * n, device="cuda", generator=g).bfloat16()
    sg = (1 + 0.1 * torch.randn(n, device="cuda", generator=g)).bfloat16()
    su = (1 + 0.1 * torch.randn(n, device="cuda", generator=g)).bfloat16()
    f = 2560**0.5 / 50
    full = T.ngpt_mlp_act(gu, sg, su, f, EPS)
    part = _small(lambda x: T.ngpt_mlp_act(x, sg, su, f, EPS), gu)
    assert torch.equal(_bits(full), _bits(part))


@needs_sm100
@pytest.mark.parametrize("rows", [2048, 4099])
def test_gated_l2norm_prefill_launch_gives_the_decode_bits(rows):
    from simpleloop.kernels import triton_ops as T

    g = torch.Generator(device="cuda").manual_seed(rows)
    n = 4096
    o = torch.randn(rows, n, device="cuda", generator=g).bfloat16()
    gate = torch.randn(rows, n, device="cuda", generator=g).bfloat16()
    s = (1 + 0.1 * torch.randn(n, device="cuda", generator=g)).bfloat16()
    full = T.gated_l2norm(o, gate, s, 0.7, EPS, gate_ready=True)
    part = _small(lambda x, y: T.gated_l2norm(x, y, s, 0.7, EPS, gate_ready=True), o, gate)
    assert torch.equal(_bits(full), _bits(part))


@needs_sm100
@pytest.mark.parametrize("rows", [2048, 3001])
def test_rope_over_every_head_gives_the_per_head_bits(rows):
    from simpleloop.kernels import triton_ops as T

    assert 0 < T.ROPE_HEADS_FROM <= 2048
    g = torch.Generator(device="cuda").manual_seed(rows)
    h, hkv, d = 16, 4, 256
    qkv = torch.randn(rows, (h + 2 * hkv) * d, device="cuda", generator=g).bfloat16()
    q, k, v = qkv.split([h * d, hkv * d, hkv * d], dim=1)
    sqk = ((1 + 0.1 * torch.randn(h * d, device="cuda", generator=g)) * 0.02).bfloat16()
    inv = 1.0 / (10000 ** (torch.arange(0, d, 2, device="cuda").float() / d))
    fr = torch.outer(torch.arange(4096, device="cuda").float(), inv)
    cs = torch.cat([fr.cos(), fr.sin()], dim=1).contiguous()
    pos = torch.randint(0, 4096, (rows,), device="cuda", generator=g)
    loc = torch.randperm(rows + 64, device="cuda", generator=g)[:rows]

    def run(qq, kk, vv, pp, ll, kb, vb):
        return T.rope_qk_store(pp, qq, kk, vv, cs, d, True, kb, vb, ll, h, hkv, q_norm_scale=sqk, q_norm_factor=800.0,
                               k_norm=True, eps=EPS)

    kb1, vb1 = (torch.zeros(rows + 64, hkv * d, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    kb2, vb2 = kb1.clone(), vb1.clone()
    q1 = run(q, k, v, pos, loc, kb1, vb1)
    q2 = torch.cat([run(q[i:i + 16], k[i:i + 16], v[i:i + 16], pos[i:i + 16], loc[i:i + 16], kb2, vb2)
                    for i in range(0, rows, 16)])
    assert torch.equal(_bits(q1), _bits(q2))
    assert torch.equal(_bits(kb1), _bits(kb2)) and torch.equal(_bits(vb1), _bits(vb2))


def test_bucket_algorithms_keep_cublas_bits(monkeypatch):
    """kernels/gemm.BUCKET_ALGOS: a prompt-sized product of a listed (M, N, K) runs the listed cuBLASLt algorithm (here
    the heuristic's first one without split K) with cuBLAS's bits, inside a CUDA graph too once an eager product
    decided it; other row counts keep cuBLAS's default; an all-zero product decides nothing; an algorithm whose first
    product differs from cuBLAS's in one bit is not taken."""
    from simpleloop.kernels import cublaslt, gemm

    dev, (m, n, k) = torch.device("cuda"), (1024, 3072, 2048)
    name = cublaslt.config_name(cublaslt.plan(0, m, n, k).config)
    monkeypatch.setitem(gemm.BUCKET_ALGOS, gemm._gpu_key(0), {(m, n, k): name})
    monkeypatch.setattr(gemm, "_BUCKET", {})
    w = (torch.randn(n, k, device=dev) * 0.02).bfloat16()
    x = torch.randn(m, k, device=dev).bfloat16()
    ref = torch.nn.functional.linear(x, w)
    with torch.no_grad():
        assert torch.equal(gemm.linear(torch.zeros_like(x), w), torch.zeros_like(ref))
        assert (0, m, n, k) not in gemm._BUCKET
        assert torch.equal(gemm.linear(x, w), ref)
        assert gemm._BUCKET[(0, m, n, k)] == cublaslt.parse_name(name)
        assert torch.equal(gemm.linear(x, w), ref)
        x2 = torch.randn(m + 64, k, device=dev).bfloat16()
        assert torch.equal(gemm.linear(x2, w), torch.nn.functional.linear(x2, w))
        assert gemm._BUCKET[(0, m + 64, n, k)] is None
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
            out = gemm.linear(x, w)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, ref)
    real = cublaslt.linear

    def off_by_one(x, w, config=None):
        out = real(x, w, config)
        out.view(torch.int16)[0, 0] += 1
        return out

    monkeypatch.setattr(gemm, "_BUCKET", {})
    monkeypatch.setattr(cublaslt, "linear", off_by_one)
    with torch.no_grad():
        assert torch.equal(gemm.linear(x, w), ref)
        assert torch.equal(gemm.linear(x, w), ref)
    assert gemm._BUCKET[(0, m, n, k)] is None


def test_listed_bucket_algorithms_give_cublas_bits_on_this_gpu():
    """Every algorithm kernels/gemm.BUCKET_ALGOS lists for this GPU and cuBLASLt version gives cuBLAS's bits at its
    row count."""
    from simpleloop.kernels import cublaslt, gemm

    listed = gemm.BUCKET_ALGOS.get(gemm._gpu_key(0), {})
    if not listed:
        pytest.skip("no listed prompt-sized algorithms for this GPU")
    g = torch.Generator(device="cuda").manual_seed(0)
    with torch.no_grad():
        for (m, n, k), name in listed.items():
            w = (torch.randn(n, k, device="cuda", generator=g) * 0.02).bfloat16()
            x = torch.randn(m, k, device="cuda", generator=g).bfloat16()
            cfg = cublaslt.parse_name(name)
            got = cublaslt.linear(x, w, cfg)
            assert torch.equal(got, torch.nn.functional.linear(x, w)), (m, n, k, name)
            # (no workspace where prefill graphs replay beside the decode graphs by default, compute capability 10's
            # side-stream prefill, which refuses a plan with one; H200's plans all take 4 bytes, and H200 runs no side
            # stream by default)
            if torch.cuda.get_device_capability(0)[0] >= 10:
                assert cublaslt.plan(0, m, n, k, cfg).ws_size == 0, (m, n, k, name)
            del w, x, got
    torch.cuda.empty_cache()
