"""Mixture-of-experts building blocks: a sigmoid top-k router (DeepSeek-V3 style, with
a score-correction bias used only for selection) and a reference expert kernel.

``experts_reference`` groups tokens by expert and loops over the experts that got
tokens; it reads each selected expert's weights once, but its per-expert loop syncs
the host, so it is the eager/correctness path. A fused (graph-capturable) grouped
GEMM kernel plugs in behind the same signature.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F


def sigmoid_topk_route(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, top_k: int, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 routing: experts = top-k of sigmoid(x W^T) + bias; weights = their sigmoid
    scores renormalised to sum 1, times ``scale``. Returns (ids [T, k], weights [T, k])."""
    scores = torch.sigmoid(F.linear(x.float(), weight.float()))
    choice = scores if bias is None else scores + bias.float()
    ids = torch.topk(choice, top_k, dim=-1, sorted=False).indices
    w = scores.gather(1, ids)
    return ids, w / (w.sum(-1, keepdim=True) + 1e-20) * scale


def experts_reference(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    act: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """sum_k weights[t, k] * w2[e] act(w13[e] x[t]) for e = ids[t, k], accumulated in
    float32 over experts in increasing id order. w13 [E, 2I, H] (gate rows, then up
    rows), w2 [E, H, I]; ``act`` maps [n, 2I] -> [n, I]. Returns x's dtype."""
    num_experts, top_k = w13.shape[0], ids.shape[1]
    out = torch.zeros(x.shape, dtype=torch.promote_types(x.dtype, torch.float32), device=x.device)
    flat = ids.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=num_experts).tolist()
    tokens = order // top_k
    flat_w = weights.reshape(-1)[order]
    off = 0
    for e, c in enumerate(counts):
        if c == 0:
            continue
        sel = tokens[off : off + c]
        y = F.linear(act(F.linear(x[sel], w13[e])), w2[e])
        out.index_add_(0, sel, y * flat_w[off : off + c, None])
        off += c
    return out.to(x.dtype)
