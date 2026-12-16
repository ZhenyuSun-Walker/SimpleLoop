"""Reference backend on ``F.scaled_dot_product_attention`` (any device, no CUDA graphs).

It is the correctness oracle for kernel backends and runs real checkpoints (slowly)
on GPU, CPU or MPS.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from simpleloop.attention.base import AttentionBackend


@dataclass
class _ReqMeta:
    tok_start: int
    tok_end: int
    kv_indices: list  # per KV family: [seq_len] rows (entries outside a window are not read)
    prefix_len: int
    seq_len: int


class TorchNativeAttnBackend(AttentionBackend):
    def init_forward_metadata(self, fb) -> None:
        tables = fb.req_to_token_pool.tables
        metas = []
        for i in range(fb.batch_size):
            start = fb.extend_start_loc[i]
            seq_len = fb.seq_lens[i]
            metas.append(
                _ReqMeta(
                    tok_start=start,
                    tok_end=start + fb.extend_lens[i],
                    kv_indices=[t[fb.req_pool_indices[i], :seq_len] for t in tables],
                    prefix_len=seq_len - fb.extend_lens[i],
                    seq_len=seq_len,
                )
            )
        fb.attn_metadata = {"reqs": metas, "masks": {}}

    def _mask(self, fb, i: int, meta: _ReqMeta, window: int | None, device) -> torch.Tensor:
        key = (i, window)
        cache = fb.attn_metadata["masks"]
        if key not in cache:
            q_pos = torch.arange(meta.prefix_len, meta.seq_len, device=device)[:, None]
            k_pos = torch.arange(meta.seq_len, device=device)[None, :]
            mask = k_pos <= q_pos
            if window is not None:
                mask &= k_pos > q_pos - window
            cache[key] = mask
        return cache[key]

    def forward(self, q, k, v, layer, fb, slot, save_kv):
        pool = fb.kv_pool
        if save_kv:
            assert k is not None and v is not None
            pool.set_kv(
                slot,
                fb.loc_of_slot(slot),
                k.view(-1, layer.num_kv_heads, layer.head_dim),
                v.view(-1, layer.num_kv_heads, layer.v_head_dim),
            )
        k_buf, v_buf = pool.get_kv(slot)
        window = fb.cache_layout.slots[slot].sliding_window
        fam = 0 if fb.kv_map is None else fb.kv_map.slot_family[slot]
        q = q.view(-1, layer.num_heads, layer.head_dim)
        out = q.new_empty(q.shape[0], layer.num_heads, layer.v_head_dim)
        gqa = layer.num_heads != layer.num_kv_heads
        for i, meta in enumerate(fb.attn_metadata["reqs"]):
            qi = q[meta.tok_start : meta.tok_end].transpose(0, 1)  # [H, ext, D]
            idx = meta.kv_indices[fam]
            ki = k_buf[idx].transpose(0, 1).to(q.dtype)  # [Hkv, S, D]
            vi = v_buf[idx].transpose(0, 1).to(q.dtype)
            mask = self._mask(fb, i, meta, window, q.device)
            oi = F.scaled_dot_product_attention(
                qi, ki, vi, attn_mask=mask, scale=layer.scaling, enable_gqa=gqa
            )
            out[meta.tok_start : meta.tok_end] = oi.transpose(0, 1)
        return out.reshape(q.shape[0], layer.num_heads * layer.v_head_dim)
