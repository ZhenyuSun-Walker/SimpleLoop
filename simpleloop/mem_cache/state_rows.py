"""Checkpointed state rows: which positions of a long prefill keep rows in a state-only KV family.

A state slot (``StateSlotSpec``: Inkling's short-convolution inputs) is read over a short window of
tokens. Within a forward the fused kernels read a token's earlier inputs from the forward's own rows;
the state rows are only read by later forwards: the request's next chunk or decode step (its last
``window - 1`` positions) and requests that resume from the prefix cache (the ``window - 1``
positions before their resume point). Written for every token, a forward's rows take what its
tokens take, and the windowed pools are sized for two forwards in flight: Inkling 2 Mini keeps
624 KiB of state per token row, so two 16384-token forwards would take 20 GB from the
full-attention KV pool.

A *sparse* forward (a scheduler prefill forward of more than ``dense_tokens`` tokens) writes the
rows of a state-only family only at
* the last ``window`` positions of each request's tokens in the forward (its next forward reads
  them; ``window`` rather than ``window - 1`` so that the same prompt sent again resumes at its
  last token), and
* the last ``window`` positions of every ``stride``-token block of positions (checkpoints:
  the prefix cache can resume there, at positions that are multiples of ``stride`` or one less).
The other tokens write nothing (their row index is the dummy row 0, whose stores the kernels
skip). A request records the spans it wrote this way (``Req.state_sparse``) until it no longer
owns their rows; the prefix cache records them per node (``TreeNode.win_stride``) and resumes
only where the rows a resumed token reads exist (``RadixCache._usable``). Outputs do not change:
no forward reads a row that was not written.

Forwards of at most ``dense_tokens`` tokens (online prompts, decode and verification steps, mixed
steps of short prompts) write every row, as before, so the prefix cache can resume anywhere in
them (a chat template's opening).

A model whose state rows are too large to keep per token (``LoopCausalLM.sparse_state_rows_only``: SenseNova-Loop's
Gated DeltaNet state, a 32 x 128 x 128 float32 matrix per layer visit) takes the rule with ``always`` set and no
checkpoints (``NO_CHECKPOINTS``): every extend forward, whoever builds it, writes rows only at each request's last
``window`` positions, and the prefix cache resumes only where an earlier forward of a request ended.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

# a stride no position reaches: a sparse span keeps no checkpoints, only its last ``window`` positions
NO_CHECKPOINTS = 1 << 62


@dataclass(frozen=True)
class StateCheckpoints:
    """The rule of one engine (``ModelRunner.state_ckpt``)."""

    stride: int  # checkpoint every ``stride`` positions
    dense_tokens: int  # forwards of at most this many tokens write every row
    families: tuple[int, ...]  # the state-only KV families the rule applies to
    windows: dict  # family -> window
    # every extend forward is sparse, also one built outside the scheduler (oracles, scorers): rows too large to
    # keep per token (``LoopCausalLM.sparse_state_rows_only``)
    always: bool = False

    def sparse(self, total_tokens: int) -> bool:
        """Whether a scheduler prefill forward of ``total_tokens`` tokens is sparse."""
        return self.always or total_tokens > self.dense_tokens

    def keep_mask(self, g: int, positions: torch.Tensor, seg_ends: torch.Tensor) -> torch.Tensor:
        """[T] bool (host): the tokens of a sparse forward that write family ``g``'s rows, from
        their positions and their request's end position in the forward."""
        w, b = self.windows[g], self.stride
        return (positions % b >= b - w) | (positions >= seg_ends - w)

    def segment_rows(self, g: int, start: int, n: int) -> int:
        """Rows family ``g`` takes for a request's ``n`` tokens from position ``start`` in a sparse forward."""
        w = self.windows[g]
        return body_rows(self.stride, w, start, start + n - w) + min(n, w)

    def forward_rows(self, g: int, tokens: int, requests: int) -> int:
        """At most how many rows of family ``g`` a scheduler forward of ``tokens`` tokens over at most
        ``requests`` requests takes."""
        if not self.sparse(tokens):
            return tokens
        w = self.windows[g]
        # (a request's span of n tokens keeps at most n // stride + 1 blocks' checkpoints and its last w)
        return min(tokens, -(-tokens // self.stride) * w + 2 * w * max(1, min(requests, tokens)))


def body_rows(stride: int, w: int, a: int, b: int) -> int:
    """Positions p in [a, b) with p % stride >= stride - w: the rows a sparse span keeps."""
    if b <= a:
        return 0

    def upto(n: int) -> int:
        return (n // stride) * w + max(0, n % stride - (stride - w))

    return upto(b) - upto(a)


def body_positions(stride: int, w: int, a: int, b: int) -> torch.Tensor:
    """The positions ``body_rows`` counts (host int64)."""
    if b <= a:
        return torch.empty(0, dtype=torch.int64)
    p = torch.arange(a, b, dtype=torch.int64)
    return p[p % stride >= stride - w]


def resume_point(stride: int, w: int, a: int, q: int) -> int:
    """The deepest position m <= q at which a span of a sparse body starting at ``a`` holds every row a
    token at m reads, given that position q (in the body) has no row: the start of q's block,
    or ``a`` (the window then lies before the span)."""
    return max(a, q - q % stride)


def owned_positions(ckpt: StateCheckpoints | None, req, g: int, a: int, b: int) -> torch.Tensor | None:
    """Positions in [a, b) at which ``req`` holds rows of family ``g`` (host int64), or None when it holds
    all of them (no sparse span overlaps)."""
    spans = getattr(req, "state_sparse", None)
    if ckpt is None or not spans or g not in ckpt.windows or b <= a:
        return None
    w = ckpt.windows[g]
    parts, cur, hole = [], a, False
    for s, e in spans:
        lo, hi = max(s, a), min(e - w, b)
        if hi <= lo:
            continue
        hole = True
        if lo > cur:
            parts.append(torch.arange(cur, lo, dtype=torch.int64))
        parts.append(body_positions(ckpt.stride, w, lo, hi))
        cur = hi
    if not hole:
        return None
    if cur < b:
        parts.append(torch.arange(cur, b, dtype=torch.int64))
    return torch.cat(parts)


def owned_count(ckpt: StateCheckpoints | None, req, g: int, a: int, b: int) -> int:
    """How many rows of family ``g`` ``req`` holds for positions [a, b)."""
    if b <= a:
        return 0
    spans = getattr(req, "state_sparse", None)
    if ckpt is None or not spans or g not in ckpt.windows:
        return b - a
    w = ckpt.windows[g]
    n = b - a
    for s, e in spans:
        lo, hi = max(s, a), min(e - w, b)
        if hi > lo:
            n -= (hi - lo) - body_rows(ckpt.stride, w, lo, hi)
    return n


def prune(ckpt: StateCheckpoints | None, req) -> None:
    """Forget the sparse spans whose bodies ``req`` no longer owns in any family."""
    spans = getattr(req, "state_sparse", None)
    if not spans or ckpt is None:
        return
    if not req.win_start:
        req.state_sparse = []
        return
    req.state_sparse = [(s, e) for s, e in spans
                        if any(req.win_start[g] < e - ckpt.windows[g] for g in ckpt.families)]
