from __future__ import annotations

import torch
from torch import nn

from simpleloop.kernels import use_triton


class LoopAttention(nn.Module):
    """One physical attention layer; ``loop_idx`` selects the KV slot of this visit.

    This module owns no weights. It resolves ``(layer_id, loop_idx)`` through the
    batch's ``CacheLayout`` and hands the slot to the attention backend, so the same
    model file works under every KV policy the layout supports.
    """

    def __init__(
        self,
        layer_id: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        scaling: float,
        v_head_dim: int | None = None,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.v_head_dim = head_dim if v_head_dim is None else v_head_dim
        self.scaling = scaling

    def fuses_rope(self, fb, q: torch.Tensor) -> bool:
        """Whether ``forward(..., rope=...)`` runs rope + the K/V write as one kernel."""
        return fb.kv_pool.dtype == q.dtype and use_triton(q)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        fb,
        loop_idx: int = 0,
        *,
        slot: int | None = None,
        save_kv: bool = True,
        rope=None,
        positions: torch.Tensor | None = None,
        q_norm: tuple | None = None,
        k_norm: bool = False,
        q_owned: bool = False,
        return_q: bool = False,
        kept: bool = False,
    ):
        """With ``rope``, q/k are unrotated and the rotation happens here: fused with the
        K/V write (and the nGPT q/k normalisations ``q_norm=(scale, factor, eps)`` /
        ``k_norm``) on the Triton path, or as a separate rope otherwise. q is rotated in
        place on the fused path. ``q_owned``: the caller does not read its q tensor after
        this call, so a backend whose kernels take contiguous queries (``contiguous_q``) may
        get them rotated into a new tensor rather than in place and copied. ``return_q``:
        return ``(output, rotated q)``, for a caller that attends again with the same
        queries (IQuest's global visit) and so must not rely on where they were written. ``kept``: the output of
        ``fb.keep_rows`` only (a pruned final layer, ``model_executor/prune.py``; every row's K/V is written), from
        a backend that may attend for those rows' queries alone (``AttentionBackend.forward_kept``)."""
        if slot is None:
            slot = fb.cache_layout.slot(self.layer_id, loop_idx)
        if rope is not None:
            if save_kv and self.fuses_rope(fb, q):
                pool = fb.kv_pool
                q = rope.rotate_and_store(
                    positions, q, k, v, pool.k_buffers[slot], pool.v_buffers[slot], fb.loc_of_slot(slot),
                    self.num_heads, self.num_kv_heads, q_norm, k_norm,
                    contiguous_q=q_owned and getattr(fb.attn_backend, "contiguous_q", False),
                )
                attend = fb.attn_backend.forward_kept if kept else fb.attn_backend.forward
                out = attend(q, None, None, self, fb, slot, False)
                return (out, q) if return_q else out
            assert q_norm is None and not k_norm, "q/k normalisation is fused only on the Triton path"
            q, k = rope(positions, q, k, fb.scratch)
        out = (fb.attn_backend.forward_kept if kept else fb.attn_backend.forward)(q, k, v, self, fb, slot, save_kv)
        return (out, q) if return_q else out
