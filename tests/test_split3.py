"""fp32 GEMMs of bf16-valued activations on bf16 tensor cores (kernels/split3.py): the
weight split is exact to fp32 precision, and the GEMMs (plain, split-K, batched) are at
least as close to fp64 as cuBLAS's fp32 GEMM."""

import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_split3_represents_fp32():
    pytest.importorskip("triton")
    from simpleloop.kernels.split3 import split3

    w = torch.randn(64, 333) * torch.logspace(-8, 8, 333)
    w3 = split3(w)
    assert w3.dtype == torch.bfloat16 and w3.shape == (3, 64, 333)
    back = w3[0].double() + w3[1].double() + w3[2].double()
    rel = ((back - w.double()).abs() / w.double().abs().clamp_min(1e-30)).max().item()
    assert rel < 2.0**-23  # fp32's own rounding unit
    out = torch.empty_like(w3)
    assert split3(w, out) is out and torch.equal(out, w3)


@cuda
@pytest.mark.parametrize("m", [16, 37, 64, 300])  # split-K decode tiles; prefill tiles
def test_router_logits_match_fp64(m):
    from simpleloop.kernels.split3 import router_logits, split3

    torch.manual_seed(0)
    x = torch.randn(m, 2304, device="cuda").to(torch.bfloat16)
    w = torch.randn(128, 2304, device="cuda") * 0.05
    ref = x.double() @ w.double().t()
    got = router_logits(x, w, split3(w))
    cub = torch.nn.functional.linear(x.float(), w)
    err = (got.double() - ref).abs().max().item()
    assert got.dtype == torch.float32 and got.shape == (m, 128)
    assert err <= max(2 * (cub.double() - ref).abs().max().item(), 1e-5)
    assert torch.equal(router_logits(x, w, split3(w)), got)  # deterministic (split-K order)


@cuda
@pytest.mark.parametrize("t", [16, 700])
def test_batched_message_up_matches_fp64(t):
    from simpleloop.kernels.split3 import gemm_split3, split3

    torch.manual_seed(1)
    g = (torch.randn(3, t, 64, device="cuda") * 2).to(torch.bfloat16)
    up = torch.randn(4, 4608, 64, device="cuda") * 0.2
    up3 = split3(up)
    got = gemm_split3(g, up3[:, :3])  # a strided slice of the stacked split, as the model passes it
    ref = torch.bmm(g.double(), up[:3].double().transpose(1, 2))
    cub = torch.bmm(g.float(), up[:3].transpose(1, 2))
    assert (got.double() - ref).abs().max().item() <= max(2 * (cub.double() - ref).abs().max().item(), 1e-5)


@cuda
@pytest.mark.parametrize("ng", [1, 3])
def test_fused_message_gates_match_fp32_path(ng):
    """Prefill message gates with the up GEMM on split bf16 terms (tensor cores) against
    the cuBLAS fp32 path."""
    from simpleloop.kernels import inkling_triton as K
    from simpleloop.kernels.split3 import split3

    torch.manual_seed(2)
    t, h, rank = 300, 512, 64
    x32 = torch.randn(ng, t, h, device="cuda")
    msg32 = torch.randn(ng, t, h, device="cuda")
    g_in = torch.randn(ng, t, 2 * h, device="cuda").to(torch.bfloat16)
    down = (torch.randn(ng, rank, 2 * h, device="cuda") * 0.05).to(torch.bfloat16)
    up = torch.randn(4, 2 * h, rank, device="cuda") * 0.2
    up = up[:ng] if ng == 3 else up[3:]
    nw = torch.rand(ng, h, device="cuda") + 0.5
    ref = K.message_gates(x32, msg32, g_in, down, up, nw, 1e-6, torch.bfloat16)
    up3 = split3(torch.cat([torch.randn(4 - ng, 2 * h, rank, device="cuda"), up]) if ng == 1 else up)
    got = K.message_gates(x32, msg32, g_in, down, up, nw, 1e-6, torch.bfloat16,
                          up3[:, 3:] if ng == 1 else up3)
    assert got.shape == ref.shape and got.dtype == torch.bfloat16
    diff = (got.float() - ref.float()).abs()
    assert diff.max().item() <= 2 * 2.0**-7 * ref.float().abs().max().item()  # a couple of bf16 ulps at most
    assert (diff > 0).float().mean().item() < 0.01


# ---- weights that hold bf16 values: one term, the same bits (Inkling 2 Mini's checkpoint stores its router and
# message-gate weights in bf16; shapes below are the model's: hidden 2304, 128 experts, gate rank 64)
def test_split_terms_keeps_one_term_for_bf16_valued_weights():
    pytest.importorskip("triton")
    from simpleloop.kernels import split3 as S3

    torch.manual_seed(3)
    w16 = (torch.randn(8, 96) * 0.1).to(torch.bfloat16).float()  # fp32 parameters loaded from a bf16 checkpoint
    w32 = w16.clone()
    w32[3, 5] += 2.0**-20  # one value that is not a bf16 value
    one = S3.split_terms(w16)
    assert one.dtype == torch.bfloat16 and one.shape == (1, 8, 96) and torch.equal(one[0].float(), w16)
    three = S3.split_terms(w32)
    assert three.shape == (3, 8, 96) and torch.equal(three, S3.split3(w32))
    # refreshed in place (captured graphs read the stack), and a one-term stack cannot take other values
    w16b = (w16 * 2).contiguous()
    assert S3.split_terms(w16b, one) is one and torch.equal(one[0].float(), w16b)
    assert S3.split_terms(w32 * 2, three) is three
    with pytest.raises(ValueError, match="SIMPLELOOP_SPLIT1"):
        S3.split_terms(w32, one)
    old = S3.ONE_TERM
    try:
        S3.ONE_TERM = False  # SIMPLELOOP_SPLIT1=0
        assert S3.split_terms(w16).shape == (3, 8, 96)
    finally:
        S3.ONE_TERM = old


@cuda
@pytest.mark.parametrize("m", [9, 16, 37, 64, 300, 1024, 1025, 8192])
def test_one_term_router_logits_equal_three_terms(m):
    """The router's split GEMM on the one-term stack of bf16-valued weights: the bits of the three-term GEMM, with
    split-K (up to 1024 tokens) and without, over the 36 K chunks of hidden 2304."""
    from simpleloop.kernels import trtllm_moe as TM
    from simpleloop.kernels.split3 import split3, split_terms

    torch.manual_seed(4)
    x = torch.randn(m, 2304, device="cuda").to(torch.bfloat16)
    w = (torch.randn(128, 2304, device="cuda") * 0.05).to(torch.bfloat16).float()
    one = split_terms(w)
    assert one.shape[0] == 1
    got = TM._router_logits(x, w, one)
    ref = TM._router_logits(x, w, split3(w))
    assert got.dtype == torch.float32 and torch.equal(got.view(torch.int32), ref.view(torch.int32))


@cuda
@pytest.mark.parametrize("t", [4, 9, 64, 700, 8192])
@pytest.mark.parametrize("ng", [3, 1])
def test_message_gates_on_one_term_up_weights_equal_three_terms(t, ng):
    """Message gates with the up GEMM on the one-term stack of bf16-valued weights against the three-term stack,
    bit for bit (up to 8 tokens both run the fp32-weight GEMV)."""
    from simpleloop.kernels import inkling_triton as K
    from simpleloop.kernels.split3 import split3, split_terms

    torch.manual_seed(5)
    h, rank = 2304, 64
    x32 = torch.randn(ng, t, h, device="cuda")
    msg32 = torch.randn(ng, t, h, device="cuda")
    g_in = torch.randn(ng, t, 2 * h, device="cuda").to(torch.bfloat16)
    down = (torch.randn(ng, rank, 2 * h, device="cuda") * 0.02).to(torch.bfloat16)
    up_all = (torch.randn(4, 2 * h, rank, device="cuda") * 0.2).to(torch.bfloat16).float()
    up = up_all[:3] if ng == 3 else up_all[3:]
    nw = (torch.rand(ng, h, device="cuda") + 0.5).to(torch.bfloat16)
    one, three = split_terms(up_all), split3(up_all)
    assert one.shape[0] == 1
    sl = (lambda s: s[:, :3]) if ng == 3 else (lambda s: s[:, 3:])
    got = K.message_gates(x32, msg32, g_in, down, up, nw, 1e-6, torch.bfloat16, sl(one))
    ref = K.message_gates(x32, msg32, g_in, down, up, nw, 1e-6, torch.bfloat16, sl(three))
    assert got.dtype == torch.bfloat16 and torch.equal(got.view(torch.int16), ref.view(torch.int16))


@cuda
@pytest.mark.parametrize("t", [9, 700, 3072, 4099, 8192, 16384])
@pytest.mark.parametrize("ng,shared", [(3, True), (3, False), (1, False)])
def test_blended_message_gates_equal_the_split_gemm_path(t, ng, shared, monkeypatch):
    """Prefill gates on one-term up weights: the up GEMM fused with the blend (``_gate_blend_kernel``, then
    ``_gate_norm_row_kernel`` as the norm) against the split GEMM and the combine kernel, bit for bit, at every
    size (the engine takes it from GATE_BLEND_MIN_TOKENS on); one h for the three gates (sliding-window layers) or
    one per gate; rows of exact zeros of both signs; token counts that do not fill a tile."""
    from simpleloop.kernels import inkling_triton as K
    from simpleloop.kernels.split3 import split_terms

    if torch.cuda.get_device_capability()[0] not in K.GATE_BLEND_ARCHS:
        pytest.skip("the blended gates run on sm_100")
    torch.manual_seed(9)
    h, rank = 2304, 64
    x32 = torch.randn(1 if shared else ng, t, h, device="cuda")
    x32[0, 7] = 0.0
    x32[0, 8] = -0.0
    x32 = x32.expand(ng, t, h) if shared else x32
    msg32 = torch.randn(ng, t, h, device="cuda")
    msg32[:, 7] = -0.0
    g_in = torch.randn(ng, t, 2 * h, device="cuda").to(torch.bfloat16)
    down = (torch.randn(ng, rank, 2 * h, device="cuda") * 0.02).to(torch.bfloat16)
    up_all = (torch.randn(4, 2 * h, rank, device="cuda") * 0.2).to(torch.bfloat16).float()
    up = up_all[:3] if ng == 3 else up_all[3:]
    up3 = split_terms(up_all)
    up3 = up3[:, :3] if ng == 3 else up3[:, 3:]
    nw = (torch.rand(ng, h, device="cuda") + 0.5).to(torch.bfloat16)
    assert K.gate_blend_ok(ng, t, h, rank, up3, torch.empty(1, device="cuda").to(torch.bfloat16)) == (
        t >= K.GATE_BLEND_MIN_TOKENS[ng])
    monkeypatch.setattr(K, "GATE_BLEND_MIN_TOKENS", {3: 0, 1: 0})
    assert K.gate_blend_ok(ng, t, h, rank, up3, torch.empty(1, device="cuda").to(torch.bfloat16))
    got = K.message_gates(x32, msg32, g_in, down, up, nw, 1e-6, torch.bfloat16, up3)
    monkeypatch.setenv("SIMPLELOOP_GATE_BLEND", "0")
    ref = K.message_gates(x32, msg32, g_in, down, up, nw, 1e-6, torch.bfloat16, up3)
    assert got.dtype == torch.bfloat16 and torch.equal(got.view(torch.int16), ref.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
                    reason="the pre-wait prefetch is enabled on sm_100 only (triton_ops.PRELOAD_ARCHS)")
@pytest.mark.parametrize("m", [1, 9, 16, 33, 64])
@pytest.mark.parametrize("terms", [1, 3])
def test_router_weight_prefetch_changes_nothing(m, terms, monkeypatch):
    """The decode router GEMM with its weight rows prefetched into L2 before the PDL wait (``gemm_split3``'s
    prefetch) against without: the same bits, Inkling 2 Mini's router shape, one-term and three-term weights."""
    from simpleloop.kernels import triton_ops as T_OPS
    from simpleloop.kernels.split3 import gemm_split3, split3, split_terms

    g = torch.Generator().manual_seed(m + terms)
    w = torch.randn(128, 2304, generator=g) * 0.05
    w3 = (split3(w) if terms == 3 else split_terms(w.to(torch.bfloat16).float())).cuda()
    assert w3.shape[0] == terms
    x = torch.randn(m, 2304, generator=g).to("cuda", torch.bfloat16)
    monkeypatch.setattr(T_OPS, "PDL_PRELOAD", True)
    plain, pref = gemm_split3(x, w3), gemm_split3(x, w3, prefetch=True)
    assert torch.equal(plain.view(torch.int32), pref.view(torch.int32))
