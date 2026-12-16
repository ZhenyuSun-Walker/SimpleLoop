"""FlashAttention backends over the page_size=1 KV pool: FA3 (``flash_attn_3``, sm90)
and FA4 (``flash-attn-4``, CuTe DSL; sm90 and sm100).

* The pool is viewed as pages of one token ([N, 1, Hkv, D]); a request's page table is
  its ``req_to_token`` row (int32). One table per batch serves every (layer, loop)
  visit of the batch: sliding windows (Dory-style local layers, IQuest's per-loop
  local window) are kernel arguments, not separate tables, so a deeper loop adds no
  metadata work.
* Prefill / chunked prefill / verify use the varlen form (cu_seqlens_q) against the
  paged cache; decode is the same call with one query per request (FA3 and FA4 pick
  their split-KV counts).
* Decode CUDA graphs: page table, KV lengths and cu_seqlens_q live in static buffers
  rewritten before each replay (outside the graph), as in SGLang's FA3 backend.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate

import torch

from simpleloop.attention.base import AttentionBackend
from simpleloop.model_executor.forward_batch import ForwardMode
from simpleloop.utils.device import copy_h2d, h2d


@dataclass(eq=False)
class _Meta:
    page_table: list  # per KV family: [B, >= max seq len] int32
    seqlens: torch.Tensor  # [B] int32, KV length incl. this forward
    cu_q: torch.Tensor  # [B + 1] int32
    max_q: int


class FlashAttnBackend(AttentionBackend):
    supports_cuda_graph = True

    def __init__(self, runner, version: int):
        if version == 3:
            from flash_attn_interface import flash_attn_with_kvcache

            self._fa3 = flash_attn_with_kvcache
        elif version == 4:
            from flash_attn.cute import flash_attn_varlen_func

            self._fa4 = flash_attn_varlen_func
        else:
            raise ValueError(f"FlashAttention version must be 3 or 4, got {version}")
        self.version = version
        self.device = runner.device
        self.req_to_token = runner.req_to_token_pool.req_to_token
        pool = runner.kv_pool
        self.k_cache = [b.unsqueeze(1) for b in pool.k_buffers]  # [tokens, page=1, Hkv, D]
        self.v_cache = [b.unsqueeze(1) for b in pool.v_buffers]
        self.windows = [s.sliding_window for s in runner.cache_layout.slots]
        self.tables = runner.req_to_token_pool.tables
        self.slot_family = [runner.slot_family.get(i, 0) for i in range(runner.cache_layout.num_slots)]

    # ------------------------------------------------------------- metadata
    def _page_table(self, req_idx: list[int], width: int, out: list | None = None) -> list:
        rows = h2d(req_idx, torch.int64, self.device)
        result = []
        for g, table in enumerate(self.tables):
            src = table[rows, :width]
            if out is None:
                result.append(src.to(torch.int32))
            else:
                out[g][: len(req_idx), :width].copy_(src)
                result.append(out[g])
        return result

    def init_forward_metadata(self, fb) -> None:
        dev = self.device
        fb.attn_metadata = _Meta(
            page_table=self._page_table(fb.req_pool_indices, max(fb.seq_lens)),
            seqlens=h2d(fb.seq_lens, torch.int32, dev),
            cu_q=h2d([0, *accumulate(fb.extend_lens)], torch.int32, dev),
            max_q=max(fb.extend_lens),
        )

    # -------------------------------------------------------------- forward
    def forward(self, q, k, v, layer, fb, slot, save_kv):
        if save_kv:
            fb.kv_pool.set_kv(
                slot, fb.loc_of_slot(slot),
                k.view(-1, layer.num_kv_heads, layer.head_dim), v.view(-1, layer.num_kv_heads, layer.v_head_dim),
            )
        md: _Meta = fb.attn_metadata
        w = self.windows[slot]
        qh = q.view(-1, layer.num_heads, layer.head_dim)
        page_table = md.page_table[self.slot_family[slot]]
        if self.version == 3:
            out = self._fa3(
                qh, self.k_cache[slot], self.v_cache[slot], cache_seqlens=md.seqlens, page_table=page_table,
                cu_seqlens_q=md.cu_q, max_seqlen_q=md.max_q, softmax_scale=layer.scaling, causal=True,
                window_size=(-1, -1) if w is None else (w - 1, 0),
            )
        else:
            out = self._fa4(
                qh, self.k_cache[slot], self.v_cache[slot], cu_seqlens_q=md.cu_q, max_seqlen_q=md.max_q,
                seqused_k=md.seqlens, page_table=page_table, softmax_scale=layer.scaling, causal=True,
                window_size=(None, None) if w is None else (w - 1, 0), num_splits=0,
            )
        if isinstance(out, tuple):
            out = out[0]
        return out.reshape(-1, layer.num_heads * layer.v_head_dim)

    # ----------------------------------------------------------- CUDA graph
    def init_cuda_graph_state(self, max_bs: int, max_context_len: int) -> None:
        dev = self.device
        self.cg_page_table = [torch.zeros(max_bs, max_context_len, dtype=torch.int32, device=dev) for _ in self.tables]
        self.cg_seqlens = torch.ones(max_bs, dtype=torch.int32, device=dev)
        self.cg_cu_q = torch.arange(max_bs + 1, dtype=torch.int32, device=dev)

    def cuda_graph_fits(self, seq_lens: list[int]) -> bool:
        return max(seq_lens) <= self.cg_page_table[0].shape[1]

    def _graph_meta(self, bs: int) -> _Meta:
        return _Meta([t[:bs] for t in self.cg_page_table], self.cg_seqlens[:bs], self.cg_cu_q[: bs + 1], 1)

    def init_forward_metadata_capture_cuda_graph(self, fb) -> None:
        assert fb.forward_mode == ForwardMode.DECODE
        self.init_forward_metadata_replay_cuda_graph(fb.batch_size, fb.req_pool_indices, fb.seq_lens)
        fb.attn_metadata = self._graph_meta(fb.batch_size)

    def init_forward_metadata_replay_cuda_graph(self, bs: int, req_pool_indices: list[int], seq_lens: list[int]) -> None:
        self._page_table(req_pool_indices, max(seq_lens), out=self.cg_page_table)
        copy_h2d(self.cg_seqlens[:bs], seq_lens, torch.int32)
