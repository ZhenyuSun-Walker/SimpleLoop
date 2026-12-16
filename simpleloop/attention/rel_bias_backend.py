"""Backend for models whose attention is ``rel_bias_attention`` (Inkling 2).

The attention math lives in the op (``attention/rel_bias_attention.py``); this backend
owns its per-batch index tables, one per window size in the layout, shared by every
(layer, loop) visit. Eager batches build them in ``init_forward_metadata``; decode
CUDA graphs and single-request prefill graphs keep them in static buffers rewritten
before each replay; a mixed graph (a prompt's rows, then one-token rows) has the prompt's
tables in buffers of its own and the one-token rows' in the decode graphs'; chunk graphs
(several requests, any prefixes) have buffers of their own too. Without the Triton path
(CPU, reference ops) the op needs no tables and none are built.
"""

from __future__ import annotations

from itertools import accumulate

import torch

from simpleloop.attention.base import AttentionBackend, graph_index_capacity
from simpleloop.kernels import has_triton, fused_kernels_enabled
from simpleloop.utils.device import _ceil4, pad_rows

# A chunk graph of n tokens keeps n + CHUNK_KV_PREFIX rows of KV indices per window: what its requests have
# cached before this forward (a prefix-cache hit, the earlier chunks of a long prompt: two of 8192 tokens), on
# top of its own tokens. The prefill kernels copy only the rows a replay uses (``gather_kv_rows``): the
# capacity costs memory (16 MB per 8192 rows for K and V), not time.
CHUNK_KV_PREFIX = 16384


class RelBiasAttnBackend(AttentionBackend):
    supports_cuda_graph = True
    supports_prefill_graph = True
    supports_mixed_graph = True  # (the prefill kernel on the prompt's rows, the decode kernel on the others)

    def __init__(self, runner):
        self.device = runner.device
        self.dummy_row = runner.req_to_token_pool.dummy_row
        self.req_to_token = runner.req_to_token_pool.req_to_token
        self.windows = sorted({s.sliding_window for s in runner.cache_layout.slots}, key=lambda w: (w is not None, w or 0))
        self.tables = {w: runner.table_for_window(w) for w in self.windows}
        self.enabled = runner.device.type == "cuda" and has_triton()

    # A table build's small arrays (per window: request rows, key starts, key counts, index offsets, query positions,
    # then the key and query offsets, bs + 1 each) go to the device as one block, ``TABLE_ROWS`` rows per window of
    # ``_ceil4(bs + 1)`` entries (16-byte aligned rows: the kernels reading them specialize on pointer alignment), one
    # pinned host tensor and one copy. A copy per array into a slice of a static buffer is an H2D copy and a strided
    # copy kernel each: Inkling 2 Mini's two windows made eight small GPU operations before every decode replay, and
    # as many host-side tensor builds (B200, 8 x 32k decode: 10 operations before the fills -> 1).
    TABLE_ROWS = 7

    def _stage(self, bs: int) -> int:
        """Entries of the staged block of a ``bs``-request build (``_build``)."""
        return len(self.windows) * self.TABLE_ROWS * _ceil4(bs + 1)

    def _build(self, req_idx, seq_lens, ext_lens, out: dict | None = None) -> dict:
        from simpleloop.kernels.triton_ops import fill_kv_indices

        bs = len(seq_lens)
        prefix = [s - e for s, e in zip(seq_lens, ext_lens)]
        q_indptr = [0, *accumulate(ext_lens)]
        rows, max_lens, totals = [], [], []
        for w in self.windows:
            starts = [0] * bs if w is None else [max(0, p - w + 1) for p in prefix]
            lens = [s - st for s, st in zip(seq_lens, starts)]
            kv_indptr = [0, *accumulate(lens)]
            rows += [req_idx, starts, lens, kv_indptr[:-1], prefix, kv_indptr, q_indptr]
            max_lens.append(max(lens, default=0))
            totals.append(kv_indptr[-1])
        width = _ceil4(bs + 1)
        host = torch.tensor(pad_rows(rows, 4), dtype=torch.int32, pin_memory=self.device.type == "cuda")
        if out is None:
            stage = host.to(self.device, non_blocking=True)
        else:  # (the views depend on bs only: a graph's replays rewrite what its capture read)
            stage = out["stage"][: self._stage(bs)].view(len(rows), width)
            stage.copy_(host, non_blocking=True)
        tables = {}
        for i, w in enumerate(self.windows):
            m = stage[i * self.TABLE_ROWS : (i + 1) * self.TABLE_ROWS]
            kv_indices = (torch.empty(totals[i], dtype=torch.int32, device=self.device) if out is None
                          else out["indices"][w])
            fill_kv_indices(self.tables[w], m[0, :bs], m[1, :bs], m[2, :bs], m[3, :bs], kv_indices, max_len=max_lens[i])
            tables[w] = dict(kv_indices=kv_indices, kv_indptr=m[5, : bs + 1], kv_pos0=m[1, :bs], q_indptr=m[6, : bs + 1],
                             q_pos0=m[4, :bs], max_q_len=max(ext_lens))
        return tables

    def _table_state(self, max_bs: int, rows: dict) -> dict:
        """Static tables for builds of up to ``max_bs`` requests: the staged block and ``rows[w]`` index entries."""
        return {"stage": torch.zeros(self._stage(max_bs), dtype=torch.int32, device=self.device),
                "indices": {w: torch.zeros(rows[w], dtype=torch.int32, device=self.device) for w in self.windows}}

    def init_forward_metadata(self, fb) -> None:
        if self.enabled and fused_kernels_enabled():
            fb.attn_metadata = self._build(fb.req_pool_indices, fb.seq_lens, fb.extend_lens)

    def forward(self, *args, **kwargs):
        raise NotImplementedError("models on this backend call rel_bias_attention directly")

    # ------------------------------------------------------------- CUDA graph
    def init_cuda_graph_state(self, max_bs: int, max_context_len: int) -> None:
        self.cg_capacity = {w: graph_index_capacity(max_bs, max_context_len, w) for w in self.windows}
        self.cg = self._table_state(max_bs, {w: self.cg_capacity[w] + max_bs for w in self.windows})
        self.cg_tables: dict[int, dict] = {}

    def cuda_graph_fits(self, seq_lens: list[int]) -> bool:
        return None not in self.cg_capacity or sum(seq_lens) <= self.cg_capacity[None]

    def init_forward_metadata_capture_cuda_graph(self, fb) -> None:
        fb.attn_metadata = self._build(fb.req_pool_indices, fb.seq_lens, fb.extend_lens, out=self.cg)

    def init_forward_metadata_replay_cuda_graph(self, bs: int, req_pool_indices: list[int], seq_lens: list[int]) -> None:
        self._build(req_pool_indices, seq_lens, [1] * bs, out=self.cg)

    # ------------------------------------------------ single-request prefill graphs
    def init_prefill_graph_state(self, max_tokens: int) -> None:
        # a fresh prompt has no prefix: every window's table is the prompt's n slots
        self.pg = self._table_state(1, {w: max_tokens for w in self.windows})

    def init_forward_metadata_capture_prefill_graph(self, fb) -> None:
        fb.attn_metadata = self._build(fb.req_pool_indices, fb.seq_lens, fb.extend_lens, out=self.pg)

    def init_forward_metadata_replay_prefill_graph(self, n: int, row: int) -> None:
        self._build([row], [n], [n], out=self.pg)

    # ------------------------------------------------------------ mixed graphs
    def init_mixed_graph_state(self, max_tokens: int) -> None:
        """The prompt part's tables of the mixed graphs: buffers of their own (a prefill graph
        may be rewritten for another prompt meanwhile), for a chunk of up to ``max_tokens``
        tokens behind as many of the prompt's earlier ones (a windowed table holds less)."""
        self.mx_capacity = 2 * max_tokens  # (a prefix of up to max_tokens, then a chunk padded to its bucket)
        self.mx = self._table_state(1, {w: self.mx_capacity for w in self.windows})

    def mixed_graph_fits(self, n: int, seq_lens: list[int], prefix: int = 0) -> bool:
        return prefix + n <= self.mx_capacity and self.cuda_graph_fits(seq_lens)

    def init_forward_metadata_capture_mixed_graph(self, fb) -> None:
        """Per window ``{"mixed": (n, prefill tables, decode tables)}``: the model runs the
        prefill kernel on the prompt's n rows and the decode kernel on the rest."""
        n, m = fb.mixed_split
        pre = self._build(fb.req_pool_indices[:1], [n], [n], out=self.mx)
        dec = self._build(fb.req_pool_indices[1:], fb.seq_lens[1:], [1] * m, out=self.cg)
        fb.attn_metadata = {w: {"mixed": (n, pre[w], dec[w])} for w in self.windows}

    def init_forward_metadata_replay_mixed_graph(self, n: int, row: int, m: int, req_pool_indices: list[int],
                                                 seq_lens: list[int], prefix: int = 0) -> None:
        self._build([row], [prefix + n], [n], out=self.mx)
        self._build(req_pool_indices, seq_lens, [1] * m, out=self.cg)

    # ------------------- chunk graphs (b requests, n tokens in all, any prefixes; model_executor/chunk_graph.py)
    # The tables hold b + 1 requests: the batch's, empty ones up to b, then the padding tokens as a request of
    # their own on the reserved row (positions 0, 1, ...; KV in the reserved slot), so that every row of the forward
    # is a query of some request and holds finite values. The prefill kernels' request count (b + 1) and query
    # bound (n) are the graph's; programs of empty requests and query blocks past a request's last return at once.
    # Each window's index table has a static capacity (``chunk_kv_rows``); ``kv_rows`` in the tables tells the
    # kernels so (they copy only the rows the replay's requests have).
    supports_chunk_graph = True
    chunk_graph_pad_request = True

    @staticmethod
    def chunk_kv_rows(n: int) -> int:
        return n + CHUNK_KV_PREFIX

    def init_chunk_graph_state(self, max_tokens: int, max_reqs: int) -> None:
        self.ch = self._table_state(max_reqs + 1, {w: self.chunk_kv_rows(max_tokens) for w in self.windows})  # (+ the padding request)

    def chunk_graph_fits(self, seq_lens: list[int], extend_lens: list[int], n: int) -> bool:
        """The batch's KV rows, the padding request's included, fit the index tables of the n-token graph."""
        pad, cap = n - sum(extend_lens), self.chunk_kv_rows(n)
        for w in self.windows:
            rows = pad + sum(s if w is None else s - max(0, s - e - w + 1) for s, e in zip(seq_lens, extend_lens))
            if rows > cap:
                return False
        return True

    def init_forward_metadata_capture_chunk_graph(self, fb) -> None:
        """``fb``: the capture batch, its b + 1 requests (the padding request included)."""
        n = fb.num_tokens
        tables = self._build(fb.req_pool_indices, fb.seq_lens, fb.extend_lens, out=self.ch)
        rows = self.chunk_kv_rows(n)
        fb.attn_metadata = {w: dict(t, kv_indices=self.ch["indices"][w][:rows], max_q_len=n, kv_rows=rows)
                            for w, t in tables.items()}

    def init_forward_metadata_replay_chunk_graph(self, n: int, b: int, req_pool_indices: list[int], seq_lens: list[int],
                                                 extend_lens: list[int]) -> None:
        """The (n, b) chunk graph's tables: the k requests (``req_pool_indices`` / ``seq_lens``, KV after the forward /
        ``extend_lens``), b - k empty ones, then the padding request of the n - sum(extend_lens) padding tokens."""
        k, pad = len(req_pool_indices), n - sum(extend_lens)
        self._build(list(req_pool_indices) + [self.dummy_row] * (b - k + 1), list(seq_lens) + [0] * (b - k) + [pad],
                    list(extend_lens) + [0] * (b - k) + [pad], out=self.ch)
