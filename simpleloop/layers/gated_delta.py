"""Gated DeltaNet (the linear attention of Qwen3-Next / Qwen3.5) with its state in per-position state rows.

Reference: HF transformers ``models/qwen3_5/modeling_qwen3_5.py`` (``Qwen3_5GatedDeltaNet`` and its PyTorch
``torch_chunk_gated_delta_rule`` / ``torch_recurrent_gated_delta_rule``, ports of flash-linear-attention's
algorithms; Apache-2.0), the oracle of ``tests/test_sensenova.py``.

One layer visit: ``in_proj`` (qkv | z | b | a in one GEMM), a depthwise causal conv (kernel K) + SiLU over qkv, q / k
L2-normalised per head (q also scaled by Dk^-0.5), ``beta = sigmoid(b)``, ``g = -exp(A_log) * softplus(a + dt_bias)``,
the gated delta rule over the request's tokens

    S_t = exp(g_t) S_{t-1} + k_t (beta_t (v_t - exp(g_t) S_{t-1}^T k_t))^T,    o_t = S_t^T q_t

(each value head h reads key head h // (Hv / Hk)), an RMSNorm of o per head gated by silu(z), and ``out_proj``.

**State rows.** Each visit owns two state slots of one window-2 family (``StateSlotSpec``): ``conv`` holds the conv's
inputs of the last K - 1 positions (model dtype) and ``rec`` the recurrent state S [Hv, Dk, Dv] (float32, the
checkpoint's ``mamba_ssm_dtype``). The row of position p holds the layer's state after token p, so a request's
tokens of a forward start from its row of the position before the first of them (none at position 0: zeros), and a
token whose row (``ForwardBatch.loc_of_state``) is not the dummy row 0 writes the state after it there. With
``LoopCausalLM.sparse_state_rows_only`` every extend forward keeps rows only at each request's last two positions
(``mem_cache/state_rows.py``): the prefix cache resumes where an earlier forward of a request ended, the next chunk
of a prompt and every decode step read the row before them. The kernels never read a row written in the same
forward: a request's state is carried from its first token to its last inside the forward.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from simpleloop.kernels import use_triton
from simpleloop.layers.linear import MergedColumnParallelLinear, RowParallelLinear
from simpleloop.loop.cache_layout import StateSlotSpec

# chunk length of the chunked rule (flash-linear-attention's and HF's)
CHUNK = 64
L2_EPS = 1e-6


def gdn_dims(config) -> SimpleNamespace:
    """Head counts and sizes of a Qwen3.5-style text config."""
    hk, hv = config.linear_num_key_heads, config.linear_num_value_heads
    dk, dv = config.linear_key_head_dim, config.linear_value_head_dim
    if hv % hk:
        raise ValueError(f"linear_num_value_heads {hv} is not a multiple of linear_num_key_heads {hk}")
    kernel = config.get("linear_conv_kernel_dim", 4)
    key_dim, value_dim = hk * dk, hv * dv
    return SimpleNamespace(hk=hk, hv=hv, dk=dk, dv=dv, kernel=kernel, key_dim=key_dim, value_dim=value_dim,
                           conv_dim=2 * key_dim + value_dim, eps=config.get("rms_norm_eps", 1e-6))


def state_slot_specs(dims: SimpleNamespace) -> dict[str, StateSlotSpec]:
    """The two state slots of one layer visit (one window-2 family: a token reads the row before it)."""
    return {
        "conv": StateSlotSpec((dims.kernel - 1) * dims.conv_dim, 2),
        "rec": StateSlotSpec(dims.hv * dims.dk * dims.dv, 2, dtype=torch.float32),
    }


class GatedRMSNorm(nn.Module):
    """HF ``Qwen3_5RMSNormGated``: RMSNorm over the last dim (plain weight), times silu(gate), in the input's dtype:
    ``(weight * norm(x).to(dtype)) * silu(gate.float())``."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        y = self.weight * xf.to(dt)
        return (y * F.silu(gate.float())).to(dt)


class _Conv(nn.Module):
    """The depthwise conv's weight under the checkpoint name ``conv1d.weight`` [C, 1, K]."""

    def __init__(self, channels: int, kernel: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels, 1, kernel))


class GatedDeltaNet(nn.Module):
    """One Gated DeltaNet layer (checkpoint names of ``linear_attn.*``; ``in_proj`` packs ``in_proj_qkv``,
    ``in_proj_z``, ``in_proj_b`` and ``in_proj_a``: shard ids 0-3 of ``STACKED``)."""

    STACKED = [
        (".in_proj.", ".in_proj_qkv.", 0),
        (".in_proj.", ".in_proj_z.", 1),
        (".in_proj.", ".in_proj_b.", 2),
        (".in_proj.", ".in_proj_a.", 3),
    ]

    def __init__(self, config, layer_id: int):
        super().__init__()
        d = self.dims = gdn_dims(config)
        self.layer_id = layer_id
        self.in_proj = MergedColumnParallelLinear(config.hidden_size, [d.conv_dim, d.value_dim, d.hv, d.hv])
        self.conv1d = _Conv(d.conv_dim, d.kernel)
        # model dtype, as HF and vLLM load them (the checkpoint stores float32)
        self.A_log = nn.Parameter(torch.empty(d.hv))
        self.dt_bias = nn.Parameter(torch.ones(d.hv))
        self.norm = GatedRMSNorm(d.dv, d.eps)
        self.out_proj = RowParallelLinear(d.value_dim, config.hidden_size)

    def split(self, proj: torch.Tensor):
        d = self.dims
        return proj.split([d.conv_dim, d.value_dim, d.hv, d.hv], dim=-1)

    def forward(self, x: torch.Tensor, fb, loop_idx: int) -> torch.Tensor:
        d = self.dims
        layout = fb.cache_layout
        conv_slot = layout.state_slot(self.layer_id, loop_idx, "conv")
        rec_slot = layout.state_slot(self.layer_id, loop_idx, "rec")
        proj = self.in_proj(x)
        if use_triton(proj):
            from simpleloop.kernels import gdn_triton as G

            if G.supported(proj, d):
                o = G.gated_delta(proj, self, fb, conv_slot, rec_slot)
                return self.out_proj(o)
        qkv, z, b, a = self.split(proj)
        o = gated_delta_reference(qkv, b, a, self, fb, conv_slot, rec_slot)  # [T, Hv, Dv]
        t = o.shape[0]
        o = self.norm(o.reshape(t * d.hv, d.dv), z.reshape(t * d.hv, d.dv)).view(t, d.value_dim)
        return self.out_proj(o)


# ------------------------------------------------------------------------------------------- reference ops
def l2norm(x: torch.Tensor, eps: float = L2_EPS) -> torch.Tensor:
    """HF's (flash-linear-attention's) ``x * rsqrt(sum(x^2) + eps)`` over the last dim."""
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def chunk_rule(q, k, v, g, beta, state, chunk: int = CHUNK):
    """The chunked gated delta rule over one request's tokens: HF ``torch_chunk_gated_delta_rule`` for one sequence
    (``use_qk_l2norm_in_kernel=True``), with the same float32 operations in the same order.

    q, k: [n, H, Dk] (the key heads already repeated per value head), v: [n, H, Dv], g, beta: [n, H] (any float
    dtype; computed in float32); ``state`` [H, Dk, Dv] float32. Returns (o [n, H, Dv] float32, the state after the
    last token)."""
    n = q.shape[0]
    q, k, v, beta, g = (x.unsqueeze(0).transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
                        for x in (q, k, v, beta, g))
    q = l2norm(q)
    k = l2norm(k)
    q = q * (q.shape[-1] ** -0.5)
    pad = (chunk - n % chunk) % chunk
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    beta, g = (F.pad(x, (0, pad)) for x in (beta, g))
    v_beta = v * beta.unsqueeze(-1)
    k_beta = k * beta.unsqueeze(-1)
    q, k, k_beta, v_beta = (x.reshape(x.shape[0], x.shape[1], -1, chunk, x.shape[-1]) for x in (q, k, k_beta, v_beta))
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk)
    upper = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).triu(1)
    cum = g.cumsum(dim=3)
    pair = (cum.unsqueeze(4) - cum.unsqueeze(3)).masked_fill(upper, float("-inf")).exp()
    ut = (k_beta @ k.transpose(-1, -2)) * pair
    intra = (q @ k.transpose(-1, -2)) * pair
    dk_beta = k_beta * cum.exp().unsqueeze(-1)
    new_v = torch.linalg.solve_triangular(ut, v_beta, upper=False, unitriangular=True)
    k_cum = torch.linalg.solve_triangular(ut, dk_beta, upper=False, unitriangular=True)
    s = state.unsqueeze(0).to(new_v)
    out = torch.zeros_like(new_v)
    q = q * cum.exp().unsqueeze(-1)
    k = k * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    decay = cum[..., -1].exp()[..., None, None]
    for i in range(q.shape[2]):
        v_new = new_v[:, :, i] - k_cum[:, :, i] @ s
        out[:, :, i] = q[:, :, i] @ s + intra[:, :, i] @ v_new
        s = s * decay[:, :, i] + k[:, :, i].transpose(-1, -2) @ v_new
    out = out.reshape(1, out.shape[1], -1, out.shape[-1])[:, :, :n]
    return out[0].transpose(0, 1), s[0]


def conv_inputs(x: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
    """[K - 1 + n, C]: the conv inputs of the K - 1 positions before a request's tokens (``prev``) and theirs."""
    return torch.cat([prev.to(x.dtype), x], dim=0)


def causal_conv(xx: torch.Tensor, weight: torch.Tensor, n: int) -> torch.Tensor:
    """Depthwise causal conv (``conv1d`` weight [C, 1, K], last tap on the current token) over ``xx``
    [K - 1 + n, C], then SiLU, rounded to xx's dtype after each as HF's bf16 ``F.conv1d`` + SiLU round."""
    kk = weight.shape[-1]
    w = weight.float()[:, 0, :]  # [C, K]
    acc = xx[0:n].float() * w[:, 0]
    for j in range(1, kk):
        acc = acc + xx[j : j + n].float() * w[:, j]
    return F.silu(acc.to(xx.dtype).float()).to(xx.dtype)


def gate_terms(b: torch.Tensor, a: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor):
    """(beta, g) as HF computes them: ``b.sigmoid()`` in b's dtype, ``-exp(A_log) * softplus(a + dt_bias)`` in
    float32."""
    beta = b.sigmoid()
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias)
    return beta, g


def gated_delta_reference(qkv, b, a, mod: GatedDeltaNet, fb, conv_slot: int, rec_slot: int) -> torch.Tensor:
    """The core of a visit on PyTorch ops, request by request: conv over the row's inputs and the forward's, the
    chunked rule from the row's state, cut after every token whose row is written (``chunk_rule`` per piece).
    Returns o [T, Hv, Dv] in qkv's dtype; writes the kept tokens' rows."""
    d = mod.dims
    pool = fb.kv_pool
    conv_buf, rec_buf = pool.state_buffers[conv_slot], pool.state_buffers[rec_slot]
    table = fb.req_to_token_pool.tables[fb.state_family(conv_slot)]
    out_rows = fb.loc_of_state(conv_slot).tolist()
    beta_all, g_all = gate_terms(b, a, mod.A_log, mod.dt_bias)
    rep = d.hv // d.hk
    out = torch.empty(qkv.shape[0], d.hv, d.dv, dtype=qkv.dtype, device=qkv.device)
    for i in range(fb.batch_size):
        s0, n = fb.extend_start_loc[i], fb.extend_lens[i]
        if n == 0:
            continue
        p0 = fb.seq_lens[i] - n  # the position of the request's first token here
        if p0 > 0:
            prev_row = int(table[fb.req_pool_indices[i], p0 - 1])
            prev_conv = conv_buf[prev_row].view(d.kernel - 1, d.conv_dim)
            state = rec_buf[prev_row].view(d.hv, d.dk, d.dv).clone()
        else:
            prev_conv = qkv.new_zeros(d.kernel - 1, d.conv_dim)
            state = torch.zeros(d.hv, d.dk, d.dv, dtype=torch.float32, device=qkv.device)
        xx = conv_inputs(qkv[s0 : s0 + n], prev_conv)
        y = causal_conv(xx, mod.conv1d.weight, n)
        q, k, v = y.split([d.key_dim, d.key_dim, d.value_dim], dim=-1)
        q = q.reshape(n, d.hk, d.dk).repeat_interleave(rep, dim=1)
        k = k.reshape(n, d.hk, d.dk).repeat_interleave(rep, dim=1)
        v = v.reshape(n, d.hv, d.dv)
        beta, g = beta_all[s0 : s0 + n], g_all[s0 : s0 + n]
        rows = out_rows[s0 : s0 + n]
        start = 0
        cuts = [j + 1 for j, r in enumerate(rows) if r != 0]
        if not cuts or cuts[-1] != n:
            cuts.append(n)
        for end in cuts:
            o, state = chunk_rule(q[start:end], k[start:end], v[start:end], g[start:end], beta[start:end], state)
            out[s0 + start : s0 + end] = o.to(qkv.dtype)
            r = rows[end - 1]
            if r != 0:
                rec_buf[r] = state.reshape(-1)
                conv_buf[r] = xx[end : end + d.kernel - 1].reshape(-1).to(conv_buf.dtype)
            start = end
    return out
