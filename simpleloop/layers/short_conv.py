"""Causal short convolutions over the token sequence, with their inputs kept in
per-token state slots (see ``CacheLayout`` state slots).

Each visit writes its inputs at the batch's token slots, then reads the ``k``-token
window of every token through ``req_to_token``. History therefore comes from the
same place as KV: prefix-cache hits, earlier prefill chunks and accepted draft
tokens all carry their conv inputs with them, and rejected tokens free theirs.
"""

from __future__ import annotations

import math

import torch


def conv_window(x: torch.Tensor, fb, slot: int, k: int) -> torch.Tensor:
    """Store ``x`` [T, C] in state slot ``slot`` and return the float32 window
    [T, k, C] (index 0 = current token, then 1, 2, ... steps back; zero before the
    start of the request)."""
    pool = fb.kv_pool
    pool.set_state(slot, fb.loc_of_state(slot), x)
    slots, valid = fb.token_window(k, fb.state_family(slot))
    win = pool.state_buffers[slot][slots].float() * valid[..., None]
    if fb.state_family(slot) in fb.sparse_rows:
        # a sparse forward (``mem_cache/state_rows.py``): most of its tokens have no row, so the
        # window's tokens in this forward come from x (the values their rows would hold), as the
        # fused kernels always take them
        lags = torch.arange(k, device=x.device)
        own = lags[None, :] <= fb.extend_offsets()[:, None].to(lags.dtype)
        rows = (torch.arange(x.shape[0], device=x.device)[:, None] - lags[None, :]).clamp(min=0)
        win = torch.where(own[..., None], x.to(pool.dtype)[rows].float(), win)
    return win


def static_short_conv(x: torch.Tensor, weight: torch.Tensor, fb, slot: int) -> torch.Tensor:
    """Depthwise causal conv with a ``conv1d``-layout weight [C, 1, k] (last tap = current
    token), plus the residual, scaled by 1/sqrt(k + 1). Returns x's dtype."""
    k = weight.shape[-1]
    win = conv_window(x, fb, slot, k)
    taps = weight.float().squeeze(1).flip(-1).t()  # [k, C], row = steps back
    out = (win * taps[None]).sum(1)
    return ((out + x.float()) / math.sqrt(k + 1)).to(x.dtype)


def dynamic_short_conv(
    x: torch.Tensor, dynamic_input: torch.Tensor, static_w: torch.Tensor, weight_proj: torch.Tensor,
    num_heads: int, fb, slot: int,
) -> torch.Tensor:
    """Causal conv whose taps are ``static_w`` [k, C] (row = steps back) plus per-token,
    per-head taps ``dynamic_input @ weight_proj.T`` [T, heads * k]; residual scaled by
    1/sqrt(2k + 1). Returns x's dtype."""
    t, c = x.shape
    k = static_w.shape[0]
    dyn = torch.nn.functional.linear(dynamic_input, weight_proj).float().view(t, num_heads, 1, k)
    taps = static_w.float().t().reshape(num_heads, c // num_heads, k) + dyn  # [T, heads, C/heads, k]
    win = conv_window(x, fb, slot, k).permute(0, 2, 1).reshape(t, num_heads, c // num_heads, k)
    out = (win * taps).sum(-1).reshape(t, c)
    return ((out + x.float()) / math.sqrt(2 * k + 1)).to(x.dtype)
