"""The decode graphs' attention tables as one host-to-device copy and one kernel per KV family.

Before each decode-graph replay the TRT-LLM-gen backend writes the step's page table (``req_to_token[rows, ::page] //
page`` as int32, for the pages of the longest request) and KV lengths into the graphs' static buffers. Written with
PyTorch ops that is a host-to-device copy of the request rows, a gather, a floor division, a cast and a copy, then a
second host-to-device copy for the lengths: six operations on the stream outside the graph, each behind a switch
between copy engine and SMs (2 to 6 us each on B200). Here the rows and lengths go over in one copy and one kernel
writes both; the tables' values are the same (``tests/test_dense_decode_kernels.py``). B200, Nanbeige, two alternating
rounds: a decode step takes 15-28 us less at batch 16 (of 3.5 ms) and 12-16 us less at batch 64 (of 5.4 ms).
``SIMPLELOOP_DECODE_TABLES=0`` keeps the PyTorch ops."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

ON = os.environ.get("SIMPLELOOP_DECODE_TABLES", "1") == "1"


# (``width``, the longest request's pages, changes every few steps: not specialized, so it compiles nothing new)
@triton.jit(do_not_specialize=["width"])
def _decode_tables_kernel(ROWS, SEQ, T, O, SO, width, stride_t, stride_o, PAGE: tl.constexpr, BLOCK: tl.constexpr,
                          HAS_SEQ: tl.constexpr):
    """Program (b, j): pages [j * BLOCK, (j + 1) * BLOCK) of request b, ``floor(T[ROWS[b], p * PAGE] / PAGE)`` as int32
    into row b of O (columns below ``width`` only); with HAS_SEQ program (b, 0) also writes SEQ[b] as int32 to SO[b]."""
    b = tl.program_id(0)
    j = tl.program_id(1)
    row = tl.load(ROWS + b).to(tl.int64)
    p = j * BLOCK + tl.arange(0, BLOCK)
    m = p < width
    v = tl.load(T + row * stride_t + p.to(tl.int64) * PAGE, mask=m, other=0)
    q = v // PAGE  # (truncates; PyTorch's ``//`` floors)
    q = tl.where((v - q * PAGE != 0) & (v < 0), q - 1, q)
    tl.store(O + b.to(tl.int64) * stride_o + p, q.to(tl.int32), mask=m)
    if HAS_SEQ:
        if j == 0:
            tl.store(SO + b, tl.load(SEQ + b).to(tl.int32))


def write_decode_tables(rows: torch.Tensor, seq: torch.Tensor, tables: list, page: int, width: int, out: list,
                        seq_out: torch.Tensor, block: int = 256) -> None:
    """``out[g][:B, :width] = (tables[g][rows, : width * page : page] // page).int()`` for every family g and
    ``seq_out[:B] = seq.int()``, B = ``rows.numel()`` (int64 device tensors)."""
    n = rows.numel()
    if not n:
        return
    grid = (n, triton.cdiv(width, block))
    assert seq_out.numel() >= n
    for g, (table, o) in enumerate(zip(tables, out)):
        # (the kernel stores without bounds against ``o``: as ``copy_`` raised on a mismatch, check on the host)
        assert table.stride(1) == 1 and o.stride(1) == 1 and o.shape[0] >= n and o.shape[1] >= width
        _decode_tables_kernel[grid](rows, seq, table, o, seq_out, width, table.stride(0), o.stride(0), PAGE=page,
                                    BLOCK=block, HAS_SEQ=g == 0, num_warps=4)
