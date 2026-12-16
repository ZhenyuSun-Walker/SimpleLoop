"""LFlash: a learned block drafter with depth-hierarchical verification for whole-stack
looped targets (trained for ByteDance/Ouro-2.6B).

Drafter. One pass over the target's layers proposes a whole block: ``block_size``
positions starting at the pending token (the *anchor*), ``[anchor, mask, mask, ...]``,
where the mask is the target's embedding of ``mask_token_id``. The pass shares the
target's embeddings, norms, MLPs and LM head; only the attention projections (q / k / v /
o per layer) are the drafter's own. Its attention reads the target's KV of loop
``memory_loop`` for the committed prefix (every position before the anchor) plus the
block's own keys, all of them (no causal mask inside the block). The logits at block
positions 1.. predict the tokens at those same positions, so one pass yields
``block_size - 1`` candidates.

Verification, two modes (``speculative_algorithm``):

* ``lflash_single``: the scheduler verifies ``[anchor, candidates]`` in one
  ``TARGET_VERIFY`` forward at full depth and accepts the matching prefix plus the
  target's own next token.
* ``lflash`` (the paper's default, *hierarchical*): the first loop alone checks the block.
  When loop 1 agrees with at least ``speculative_lflash_min_match`` candidates, those rows
  are kept, loop 1's next token becomes the next anchor and another block is drafted
  behind them (the drafter reads the kept rows' loop-1 KV where it would read
  ``memory_loop`` KV); this repeats while loop 1 keeps agreeing. The remaining loops then
  run once over the whole window from the kept loop-1 states (``LoopRunner.run_loops``),
  and the final predictions decide what is accepted. A window can thus span several
  blocks for the cost of one deep pass.

* ``lflash`` runs hierarchical rounds only for decode batches of at most
  ``speculative_lflash_hierarchy_max_batch`` requests (default 1), and chooses between the
  two round types there (``speculative_lflash_adaptive``, on by default). What a window
  buys depends on the text (on short answers loop 1 extends most windows, on long
  reasoning traces few) and on the load (an extension costs a drafter pass and a
  first-loop pass whether one request or the whole batch still extends). Measured on
  H200 and B200 (2026-11-30, seven-set mix and GSM8K, concurrency 1-32): for one request,
  hierarchical rounds were 11-21% faster than single-block ones on GSM8K and 4-11% slower
  on the mix (the chooser: +4% to +19% and -8% to +5%); for two or more requests, at most
  2% faster (within run-to-run variation) and up to 19% slower, and choosing per round
  cost up to 6%. ``ModeChooser`` measures the emitted tokens per second of both round
  types per batch-size bucket and runs the faster one, retrying the other every
  ``ModeChooser.EXPLORE`` rounds.

Both are lossless: every emitted token is the full-depth target's choice given the
tokens before it.
"""

from __future__ import annotations

import collections
import contextlib
import json
import logging
import os
import time

import torch
import torch.nn.functional as F

from simpleloop.kernels.gemm import linear
from simpleloop.managers.schedule_batch import build_forward_batch, forward_batch_over, kv_needs, release_tail
from simpleloop.model_executor.forward_batch import ForwardMode
from simpleloop.speculative.base import SpecWorker, register_spec_algorithm
from simpleloop.utils.device import h2d

logger = logging.getLogger(__name__)

# what this decoder implements of the drafter's training contract (metadata.json)
_CONTRACT = {"mask_embedding": "frozen_target_lookup", "label_alignment": "same_position",
             "memory_prefix": "position < anchor"}
_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
DRAFT_BLOCKS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)  # blocks per drafter graph (padded)
CAPTURE_AT_STARTUP = True  # benchmarks may turn it off to compare with first-use capture
PROFILE_RANGES = False  # benchmarks: name the phases of a round for torch.profiler


def _extend_tokens() -> tuple:
    from simpleloop.model_executor.cuda_graph_runner import EXTEND_TOKENS

    return EXTEND_TOKENS


def _rng(name: str):
    return torch.profiler.record_function(name) if PROFILE_RANGES else contextlib.nullcontext()


class Phases:
    """Wall time per phase of the rounds, with a device synchronization at every boundary
    (benchmarks only: ``worker.phases = Phases()``)."""

    def __init__(self):
        self.seconds: dict[str, float] = {}
        self.count: dict[str, int] = {}
        self._t = None

    def start(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._t = time.perf_counter()

    def mark(self, name: str) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        now = time.perf_counter()
        self.seconds[name] = self.seconds.get(name, 0.0) + now - self._t
        self.count[name] = self.count.get(name, 0) + 1
        self._t = now


def segmented_attention_reference(q, k, v, mem, shallow, table, rows, committed, prefix, heads, kv_heads, scale):
    """The drafter's attention in plain PyTorch (any device): the ``block`` queries of
    request i attend to its prefix KV and to every key of its own block.

    q [n * block, heads * D], k / v [n * block, kv_heads * D] (rotated). The prefix of
    request i is ``table[rows[i], :prefix[i]]``: positions below ``committed[i]`` are read
    from the ``mem`` buffers (K, V), the rest (a window the first loop kept) from
    ``shallow``. Returns [n * block, heads * D]."""
    n = len(rows)
    block = q.shape[0] // n
    d = q.shape[1] // heads
    qh = q.view(n, block, heads, d).transpose(1, 2)  # [n, H, block, D]
    kh = k.view(n, block, kv_heads, d)
    vh = v.view(n, block, kv_heads, d)
    out = q.new_empty(n, block, heads, d)
    for i in range(n):
        idx = table[rows[i], : prefix[i]]
        c = committed[i]
        keys = [mem[0][idx[:c]], kh[i]] if c == prefix[i] else [mem[0][idx[:c]], shallow[0][idx[c:]], kh[i]]
        vals = [mem[1][idx[:c]], vh[i]] if c == prefix[i] else [mem[1][idx[:c]], shallow[1][idx[c:]], vh[i]]
        ki = torch.cat(keys, 0).transpose(0, 1).to(q.dtype)  # [Hkv, prefix + block, D]
        vi = torch.cat(vals, 0).transpose(0, 1).to(q.dtype)
        o = F.scaled_dot_product_attention(qh[i], ki, vi, scale=scale, enable_gqa=heads != kv_heads)
        out[i] = o.transpose(0, 1)
    return out.view(n * block, heads * d)


class LFlashDrafter:
    """The drafter's attention projections and its block pass over a target model."""

    def __init__(self, runner, directory: str):
        from safetensors.torch import load_file

        self.runner = runner
        model = runner.model
        if not hasattr(model, "draft_pass"):
            raise ValueError(f"{type(model).__name__} has no drafter pass (LFlash targets whole-stack looped models: Ouro)")
        with open(os.path.join(directory, "metadata.json")) as f:
            meta = json.load(f)
        contract = meta.get("contract", {})
        cfg = contract.get("config", {})
        if meta.get("format_version") != 2:
            raise ValueError(f"LFlash drafter: unsupported format_version {meta.get('format_version')!r} (expected 2)")
        for key, want in _CONTRACT.items():
            if contract.get(key) != want:
                raise ValueError(f"LFlash drafter: {key}={contract.get(key)!r}, this decoder implements {want!r}")
        self.block_size = int(cfg["block_size"])
        self.mask_token_id = int(cfg["mask_token_id"])
        self.memory_loop = int(cfg["memory_loop"])  # 1-based: the loop whose KV the drafter reads
        self.target_model = cfg.get("target_model")
        self.target_revision = cfg.get("target_revision")
        if self.block_size < 2:
            raise ValueError("LFlash drafter: block_size must be at least 2")
        if not 0 <= self.mask_token_id < runner.hf_config.vocab_size:
            raise ValueError("LFlash drafter: mask_token_id is outside the target's vocabulary")
        if runner.runtime.kv_policy != "per_loop" or not 1 <= self.memory_loop <= runner.max_loops:
            raise ValueError(
                f"LFlash drafter reads the KV of loop {self.memory_loop}: the target must keep per-loop KV "
                f"for at least that many loops (kv_policy={runner.runtime.kv_policy}, max_loops={runner.max_loops})"
            )
        want_dtype = _DTYPES.get(cfg.get("dtype", "bfloat16"))
        if want_dtype is not None and want_dtype != runner.dtype:
            logger.warning("LFlash drafter was trained in %s; the target runs in %s", cfg.get("dtype"), runner.dtype)

        layers = list(model.model.layers)
        tensors = load_file(os.path.join(directory, "drafter.safetensors"))
        names = {f"attentions.{i}.{p}_proj.weight" for i in range(len(layers)) for p in "qkvo"}
        if set(tensors) != names:
            odd = sorted(set(tensors) ^ names)[:4]
            raise ValueError(f"LFlash drafter: expected q/k/v/o projections for {len(layers)} layers, mismatch at {odd}")
        self.qkv, self.o = [], []
        for i, layer in enumerate(layers):
            proj = layer.self_attn.qkv_proj
            parts = [tensors.pop(f"attentions.{i}.{p}_proj.weight") for p in "qkv"]
            sizes = [proj.q_size, proj.kv_size, proj.kv_size]
            o = tensors.pop(f"attentions.{i}.o_proj.weight")
            hidden = layer.self_attn.o_proj.weight.shape[0]
            if [tuple(t.shape) for t in parts] != [(s, hidden) for s in sizes] or tuple(o.shape) != (hidden, proj.q_size):
                raise ValueError(f"LFlash drafter: layer {i} projections do not match the target's attention shapes")
            self.qkv.append(torch.cat(parts, 0).to(runner.device, runner.dtype).contiguous())
            self.o.append(o.to(runner.device, runner.dtype).contiguous())
        layout = runner.cache_layout
        self.mem_slots = [layout.slot(l.self_attn.attn.layer_id, self.memory_loop - 1) for l in layers]
        self.shallow_slots = [layout.slot(l.self_attn.attn.layer_id, 0) for l in layers]
        self.passes = 0
        self.graphs: dict[tuple[int, int, bool], tuple] = {}
        self.g_meta = None
        logger.info("LFlash drafter: %d layers, block %d, reads loop-%d KV, trained for %s@%s", len(layers),
                    self.block_size, self.memory_loop, self.target_model, (self.target_revision or "")[:12])

    @torch.no_grad()
    def draft(self, rows: list[int], anchors: list[int], prefix: list[int], committed: list[int] | None = None) -> torch.Tensor:
        """Candidates for block positions 1.. of each request: int64 [n, block_size - 1] on
        the device. ``prefix[i]``: the anchor's position (every earlier position is the
        drafter's memory); ``committed[i]`` (default: the prefix): positions below it are
        read from loop ``memory_loop``'s KV, the rest from loop 1's (a kept window)."""
        committed = prefix if committed is None else committed
        self.passes += 1
        if self.fused:
            from simpleloop.kernels.lflash_triton import splits_for

            splits, shallow = splits_for(max(prefix), len(rows)), committed != prefix
            gr = self.runner.graph_runner
            nb = gr._bucket(DRAFT_BLOCKS, len(rows)) if gr is not None else None
            if nb is not None:
                return self._replay(nb, splits, shallow, rows, anchors, prefix, committed)
            meta = h2d([rows, anchors, prefix, committed], torch.int64, self.runner.device)
            return self.block_pass(meta[0], meta[1], meta[2], meta[3], splits, shallow)
        meta = h2d([rows, anchors, prefix, committed], torch.int64, self.runner.device)
        return self.block_pass(meta[0], meta[1], meta[2], meta[3], host=(rows, committed, prefix))

    @torch.no_grad()  # with autograd on, the fused norms and the small-M GEMMs fall back to reference ops
    def capture_graphs(self, max_blocks: int, shallow_variants: tuple[bool, ...]) -> int:
        """Capture the pass's graphs for up to ``max_blocks`` blocks now (start-up): every
        attention variant a context of the server's length can need."""
        from simpleloop.kernels.lflash_triton import TILE, splits_for

        gr = self.runner.graph_runner
        if gr is None or not self.fused:
            return 0
        ctx = self.runner.max_context_len
        n_new = 0
        for nb in reversed([x for x in DRAFT_BLOCKS if x <= max_blocks]):
            # the split counts a prefix of up to the context length can ask for with nb blocks
            # (fewer blocks than a padded graph holds ask for the same or more splits: both captured)
            variants = sorted({splits_for(x, b) for x in range(0, ctx + TILE, TILE) for b in {nb, self._blocks_below(nb)}})
            for splits in variants:
                for shallow in shallow_variants:
                    if (nb, splits, shallow) not in self.graphs:
                        self._replay(nb, splits, shallow, [gr.dummy_row] * nb, [0] * nb, [0] * nb, [0] * nb)
                        n_new += 1
        return n_new

    @staticmethod
    def _blocks_below(nb: int) -> int:
        """The smallest block count that pads to the graph of ``nb`` blocks."""
        i = DRAFT_BLOCKS.index(nb)
        return DRAFT_BLOCKS[i - 1] + 1 if i else 1

    @torch.no_grad()
    def _replay(self, nb: int, splits: int, shallow: bool, rows, anchors, prefix, committed) -> torch.Tensor:
        """The pass from a CUDA graph per (blocks, attention variant); blocks beyond the
        real ones read the dummy row with an empty prefix. The result is the graph's
        output, in the memory pool every engine graph shares: valid until the next replay
        of any of them (copy it to keep it longer)."""
        gr, n = self.runner.graph_runner, len(rows)
        if self.g_meta is None:  # rows, anchors, prefix, committed
            self.g_meta = torch.zeros(4, DRAFT_BLOCKS[-1], dtype=torch.int64, device=self.runner.device)
        key = (nb, splits, shallow)
        if key not in self.graphs:
            t0 = time.perf_counter()
            self.g_meta.zero_()
            self.g_meta[0].fill_(gr.dummy_row)
            m = self.g_meta
            self.graphs[key] = gr.capture_fn(lambda: self.block_pass(m[0, :nb], m[1, :nb], m[2, :nb], m[3, :nb], splits, shallow))
            logger.debug("captured LFlash drafter graph (%d blocks, %d splits%s) in %.2fs", nb, splits,
                         ", loop-1 window" if shallow else "", time.perf_counter() - t0)
        pad = nb - n
        host = [rows + [gr.dummy_row] * pad, anchors + [0] * pad, prefix + [0] * pad, committed + [0] * pad]
        self.g_meta[:, :nb].copy_(h2d(host, torch.int64, self.runner.device))
        graph, out = self.graphs[key]
        graph.replay()
        return out[:n]

    @property
    def fused(self) -> bool:
        """Whether the pass runs on the Triton attention (CUDA; blocks of 16 to 64)."""
        from simpleloop.kernels import fused_kernels_enabled, has_triton

        return (fused_kernels_enabled() and self.runner.device.type == "cuda" and has_triton()
                and 16 <= self.block_size <= 64 and self.block_size & (self.block_size - 1) == 0)

    def block_pass(self, rows, anchors, prefix, committed, splits: int = 1, has_shallow: bool = False, host=None):
        """The drafter's pass on device tensors (int64 [n] each): everything that varies
        between calls is read from them, so the fused path can be captured in a CUDA graph
        (``splits`` / ``has_shallow`` pick the attention kernel's variant). ``host``: the
        (rows, committed, prefix) lists for the PyTorch reference attention."""
        runner, n, b = self.runner, rows.shape[0], self.block_size
        dev = runner.device
        ids = torch.full((n, b), self.mask_token_id, dtype=torch.int64, device=dev)
        ids[:, 0] = anchors
        positions = (prefix[:, None] + torch.arange(b, device=dev)[None, :]).reshape(-1)
        pool, table = runner.kv_pool, runner.req_to_token_pool.req_to_token
        scratch: dict = {}

        def attn(layer, h):
            a = layer.self_attn
            i = a.attn.layer_id
            q, k, v = a.qkv_proj.split(linear(h, self.qkv[i]))
            q, k = a.rotary_emb(positions, q, k, scratch)
            mem, shallow = pool.get_kv(self.mem_slots[i]), pool.get_kv(self.shallow_slots[i])
            if host is None:
                from simpleloop.kernels.lflash_triton import block_attention

                o = block_attention(q, k, v, mem, shallow, table, rows, committed, prefix, a.attn.num_heads,
                                    a.attn.num_kv_heads, b, a.attn.scaling, splits, has_shallow)
            else:
                o = segmented_attention_reference(q, k, v, mem, shallow, table, *host, a.attn.num_heads,
                                                  a.attn.num_kv_heads, a.attn.scaling).contiguous()
            return linear(o, self.o[i])

        hidden = runner.model.draft_pass(ids.view(-1), attn)
        logits = runner.model.compute_logits(hidden.view(n, b, -1)[:, 1:].reshape(n * (b - 1), -1))
        return logits.argmax(dim=-1).view(n, b - 1)


class ModeChooser:
    """Hierarchical or single-block rounds, by measured throughput.

    For each batch-size bucket (1, 2-3, 4-7, 8-15, ...) it keeps the tokens emitted and the
    wall time (drafting through acceptance, which ends in a device synchronization) of the
    last ``WINDOW`` rounds of each type, runs the type with the higher tokens per second,
    and every ``EXPLORE``-th round of the bucket the other one, so that a change of text or
    load is noticed. Until both types have ``MIN_SAMPLES`` rounds they alternate. (Timing
    whole cycles instead, up to the next round's start, chose worse: 2026-11-30.)"""

    EXPLORE = 16
    WINDOW = 32
    MIN_SAMPLES = 8

    def __init__(self):
        from collections import deque

        self._deque = deque
        self.samples: dict[tuple[int, str], "deque"] = {}
        self.rounds: dict[int, int] = {}
        self.picked: dict[str, int] = {"hierarchy": 0, "single": 0}

    @staticmethod
    def bucket(n: int) -> int:
        return n.bit_length()

    def rate(self, b: int, mode: str) -> float | None:
        q = self.samples.get((b, mode))
        if not q or len(q) < self.MIN_SAMPLES:
            return None
        return sum(t for t, _ in q) / max(sum(s for _, s in q), 1e-9)

    def pick(self, n: int) -> str:
        b = self.bucket(n)
        k = self.rounds.get(b, 0)
        self.rounds[b] = k + 1
        h, s = self.rate(b, "hierarchy"), self.rate(b, "single")
        if h is None or s is None:
            mode = ("hierarchy", "single")[k % 2]
        else:
            best, other = ("hierarchy", "single") if h >= s else ("single", "hierarchy")
            mode = other if k % self.EXPLORE == 0 else best
        self.picked[mode] += 1
        return mode

    def record(self, n: int, mode: str, tokens: int, seconds: float) -> None:
        if seconds > 0:
            self.samples.setdefault((self.bucket(n), mode), self._deque(maxlen=self.WINDOW)).append((tokens, seconds))


@register_spec_algorithm("lflash_single")
class LFlashSingleWorker(SpecWorker):
    """One drafted block per round, verified by one full-depth forward."""

    def __init__(self, runner, args):
        super().__init__(runner, args)
        if not args.speculative_draft_model_path:
            raise ValueError("LFlash needs speculative_draft_model_path (drafter.safetensors + metadata.json)")
        if len(runner.allocators) != 1:
            raise NotImplementedError("LFlash with windowed KV families")
        self.drafter = LFlashDrafter(runner, args.speculative_draft_model_path)
        self.block = self.drafter.block_size
        self.num_draft_tokens = self.block - 1  # the block size is the checkpoint's, not a server choice
        self.fold_prefill = bool(args.speculative_lflash_fold_prefill)
        self._capture()
        self.phases: Phases | None = None
        self.trace: list | None = None  # benchmarks: (rid, anchor position, tokens emitted) per round
        self.stats: collections.Counter = collections.Counter()  # benchmarks: rounds, passes, rows

    def on_verified(self, reqs, accepted):
        if self.trace is not None:
            self.trace.extend((r.rid, r.kv_committed_len, len(a)) for r, a in zip(reqs, accepted))

    @torch.no_grad()
    def _capture(self, hierarchy_batch: int = 0) -> None:
        """Every graph the rounds can replay, at start-up (a first-use capture inside a running batch
        costs 0.1-0.5 s): the drafter pass per block count; the target over one block at full depth
        (single-block verification) and, for hierarchical rounds of up to ``hierarchy_batch``
        requests, over one block in loop 1 and over a window in the remaining loops."""
        gr = self.runner.graph_runner
        if gr is None or not gr.extend_ok or not CAPTURE_AT_STARTUP:
            return
        from simpleloop.model_executor.cuda_graph_runner import EXTEND_TOKENS

        t0 = time.perf_counter()
        max_bs = min(self.args.max_running_requests, gr.max_bs)
        hier_bs = min(max_bs, hierarchy_batch)
        depth = self.runner.default_loops
        block = (gr._bucket(EXTEND_TOKENS, self.block),)
        # with folded prefills a verification forward has slots beyond the running requests
        slots = gr.extend_max_bs if self.fold_prefill and max_bs > 1 else max_bs
        n = gr.capture_extend_graphs(gr.extend_shapes(slots, block), 0, depth)
        n_drafter = self.drafter.capture_graphs(max_bs, (False,))
        if hier_bs:
            n_drafter += self.drafter.capture_graphs(hier_bs, (True,))  # blocks behind a kept window
            n += gr.capture_extend_graphs(gr.extend_shapes(hier_bs, block), 0, 1)
            hidden = self.runner.model.config.hidden_size
            state = {"h": torch.zeros(1, hidden, dtype=self.runner.dtype, device=self.runner.device)}
            n += gr.capture_extend_graphs(gr.extend_shapes(hier_bs, EXTEND_TOKENS), 1, depth, state)
        logger.info("captured %d LFlash target graphs and %d drafter graphs in %.1fs", n, n_drafter,
                    time.perf_counter() - t0)

    def _max_drafts(self, req) -> int:
        """Tokens that may still follow the pending one (output budget and context)."""
        p = req.sampling_params
        return max(0, min(p.max_new_tokens - len(req.output_ids) - 1, self.runner.max_context_len - len(req.fill_ids) - 1))

    def _draftable(self, req, position: int) -> bool:
        """Whether a block at ``position`` (the anchor's) has its memory and its positions."""
        return req.num_loops >= self.drafter.memory_loop and position + self.block <= self.runner.max_context_len

    def folds_prefill(self, sched, reqs, new_reqs, chunks) -> bool:
        """A single-block round carries the prompts of requests admitted just now when they are
        whole (no chunked prefill), run at the round's depth and fit the verification graphs:
        a slot per running request and ``ceil(tokens / block)`` per prompt. One forward over the
        blocks and the prompts costs little more than the blocks alone (B200, 16 requests:
        13.8 ms; a prefill forward of its own 10.4 ms plus its launch), and the decoding
        requests do not wait for it."""
        if not self.fold_prefill or not reqs or sched.chunked_req is not None:
            return False
        depth = reqs[0].num_loops
        if depth < self.drafter.memory_loop or any(r.num_loops != depth for r in reqs) or any(r.num_loops != depth for r in new_reqs):
            return False
        if any(n != len(r.fill_ids) - r.kv_committed_len or n < 1 for r, n in zip(new_reqs, chunks)):
            return False
        gr = self.runner.graph_runner
        if gr is None or not gr.extend_ok:
            return True  # eager forwards take any shape
        slots = len(reqs) + sum(-(-n // self.block) for n in chunks)
        bs = gr._bucket(self._fold_buckets(gr, depth), slots)
        return bs is not None

    def _fold_buckets(self, gr, depth: int) -> tuple:
        """Slot counts of the captured full-depth verification graphs (no capture on first use
        for a folded prefill: it would stall the round by more than the prefill)."""
        key = (len(gr.extend_graphs), depth)
        if getattr(self, "_fold_key", None) != key:
            n = gr._bucket(_extend_tokens(), self.block)
            self._fold_sizes = tuple(sorted(k[0] for k in gr.extend_graphs if k[1:] == (n, 0, depth)))
            self._fold_key = key
        return self._fold_sizes

    @torch.no_grad()
    def draft_and_verify(self, sched, reqs, prefill=None):
        """A single-block round: the candidates go from the drafter into the verification batch on the
        device (the host builds that batch while the drafter runs, and reads the candidates only after
        the verification is launched). ``None`` (the scheduler's propose + verify path) when nobody
        can draft or the KV pool is short. ``prefill``: see ``SpecWorker.draft_and_verify``."""
        return self._single_round(sched, reqs) if prefill is None else self._single_round(sched, reqs, prefill)

    def _single_round(self, sched, reqs, prefill=None):
        runner = self.runner
        width = [1 + (min(self.block - 1, self.max_draft_len(r)) if self._draftable(r, r.kv_committed_len) else 0)
                 for r in reqs]
        drafting = [i for i, w in enumerate(width) if w > 1]
        new_reqs, chunks = prefill or ([], [])
        if not drafting or not sched._ensure(kv_needs(runner, reqs + new_reqs, width + chunks)):
            return None
        ph = self.phases
        if ph is not None:
            ph.start() if ph._t is None else ph.mark("verify+commit")
        sub = [reqs[i] for i in drafting]
        self.stats["single_rounds"] += 1
        self.stats["single_reqs"] += len(reqs)
        if new_reqs:
            self.stats["folded_prefills"] += len(new_reqs)
            self.stats["folded_tokens"] += sum(chunks)
        # [k, block - 1] on the device; a copy, because the drafter graph's output lives in the graph
        # pool, which the verification graph's replay may reuse before the host reads the candidates
        with _rng(f"lf.draft#{len(sub)}"):
            cand = self.drafter.draft([r.req_pool_idx for r in sub], [r.output_ids[-1] for r in sub],
                                      [r.kv_committed_len for r in sub]).clone()
        for r in sub:
            r.spec_draft_blocks += 1
        with _rng(f"lf.verify#{len(reqs)}"):
            tokens = [[r.output_ids[-1]] + [0] * (w - 1) for r, w in zip(reqs, width)]  # candidates follow on the device
            # the prompts of the requests admitted just now, behind the blocks
            tokens += [r.fill_ids[r.kv_committed_len : r.kv_committed_len + n] for r, n in zip(new_reqs, chunks)]
            sched._drop_stale_window_locks(reqs)
            fb = build_forward_batch(runner, ForwardMode.TARGET_VERIFY, reqs + new_reqs, tokens, logits_mode="all")
            assert fb is not None, "_ensure reserved the rows"
            dst, src = [], []
            for k, i in enumerate(drafting):
                o = fb.extend_start_loc[i]
                dst.extend(range(o + 1, o + width[i]))
                src.extend(range(k * (self.block - 1), k * (self.block - 1) + width[i] - 1))
            idx = h2d([dst, src], torch.int64, runner.device)
            fb.input_ids[idx[0]] = cand.reshape(-1)[idx[1]]
            if ph is not None:
                ph.mark("draft")
            if new_reqs:
                # logits of the blocks' rows and of each prompt's last token
                n_blocks = sum(width)
                first = len(reqs)
                last = [fb.extend_start_loc[first + j] + n - 1 for j, n in enumerate(chunks)]
                rows = h2d(list(range(n_blocks)) + last, torch.int64, runner.device)
                logits = runner.forward(fb, extend_slot=self.block, logits_rows=rows)
            else:
                logits = runner.forward(fb)
        with _rng("lf.cand_host"):
            host = cand.tolist()  # waits for the drafter only: the verification is queued behind it
        drafts = [[] for _ in reqs]
        for k, i in enumerate(drafting):
            drafts[i] = host[k][: width[i] - 1]
        if new_reqs:
            return drafts, logits[:n_blocks], logits[n_blocks:]
        return drafts, logits

    def propose(self, reqs):
        picked = [i for i, r in enumerate(reqs) if self.max_draft_len(r) > 0 and self._draftable(r, r.kv_committed_len)]
        drafts: list[list[int]] = [[] for _ in reqs]
        ph = self.phases
        if ph is not None:
            ph.start() if ph._t is None else ph.mark("verify+commit")
        if picked:
            sub = [reqs[i] for i in picked]
            cands = self.drafter.draft([r.req_pool_idx for r in sub], [r.output_ids[-1] for r in sub],
                                       [r.kv_committed_len for r in sub]).tolist()
            for i, r, c in zip(picked, sub, cands):
                drafts[i] = c[: self.max_draft_len(r)]
                r.spec_draft_blocks += 1
        if ph is not None:
            ph.mark("draft")
        return drafts


@register_spec_algorithm("lflash")
class LFlashWorker(LFlashSingleWorker):
    """Hierarchical verification: loop 1 extends the window, the other loops finish it."""

    def __init__(self, runner, args):
        super().__init__(runner, args)
        self.min_match = args.speculative_lflash_min_match
        self.max_blocks = args.speculative_lflash_max_blocks or 1 << 30
        self.min_active = args.speculative_lflash_min_active
        self.hierarchy_max_batch = args.speculative_lflash_hierarchy_max_batch
        self.adaptive_max_batch = args.speculative_lflash_adaptive_max_batch
        if (self.min_match < 1 or self.max_blocks < 1 or not 0.0 <= self.min_active <= 1.0
                or self.hierarchy_max_batch < 0):
            raise ValueError("speculative_lflash_min_match / max_blocks must be >= 1, min_active in [0, 1], "
                             "hierarchy_max_batch >= 0")
        self.chooser = ModeChooser() if args.speculative_lflash_adaptive else None
        self._round: tuple | None = None  # (mode, requests, start) of the round being timed
        self._capture(self.hierarchy_max_batch)

    def on_verified(self, reqs, accepted):
        super().on_verified(reqs, accepted)
        if self._round is not None:
            mode, n, t0 = self._round
            self._round = None
            if n == len(reqs):
                self.chooser.record(n, mode, sum(len(a) for a in accepted), time.perf_counter() - t0)

    # propose (inherited): a single-block round, when draft_and_verify hands a round back (mixed depths, the
    # KV pool short of a window's first blocks, or the load policy below)

    @staticmethod
    def _stops(sched, req) -> set[int]:
        p = req.sampling_params
        ids = set(p.stop_token_ids or ())
        return ids if p.ignore_eos else ids | sched.eos_token_ids

    def _shallow_accept(self, block: list[int], predicted: list[int]) -> list[int]:
        """What the first loop would emit for ``block`` (``predicted[j]``: its token after
        ``block[: j + 1]``): the candidates it confirms, then its own next token."""
        for j in range(len(block) - 1):
            if predicted[j] != block[j + 1]:
                return predicted[: j + 1]
        return predicted

    @torch.no_grad()
    def draft_and_verify(self, sched, reqs, prefill=None):
        self._round = None
        depth = reqs[0].num_loops
        if depth < 2 or depth < self.drafter.memory_loop or any(r.num_loops != depth for r in reqs):
            return None
        if prefill is not None:  # a prompt rides in a full-depth forward: such a round is a single-block one
            return self._single_round(sched, reqs, prefill)
        if len(reqs) > self.hierarchy_max_batch:
            return self._single_round(sched, reqs)
        mode = "hierarchy"
        if self.chooser is not None and len(reqs) <= self.adaptive_max_batch:
            mode = self.chooser.pick(len(reqs))
            self._round = (mode, len(reqs), time.perf_counter())
        out = self._single_round(sched, reqs) if mode == "single" else self._window_round(sched, reqs, depth)
        if out is None:
            self._round = None  # the scheduler's own path runs this round: not a sample of the picked type
        return out

    def _window_round(self, sched, reqs, depth: int):
        """A hierarchical round: windows grown by loop 1, finished by the remaining loops."""
        runner, b, max_ctx = self.runner, self.block, self.runner.max_context_len
        n = len(reqs)
        start = [r.kv_committed_len for r in reqs]
        limit = [1 + self._max_drafts(r) for r in reqs]  # tokens a window may hold, the anchor included
        if not any(limit[i] >= 2 and start[i] + b <= max_ctx for i in range(n)):
            return None  # nobody can draft: one plain decode step
        stops = [self._stops(sched, r) for r in reqs]
        window: list[list[int]] = [[] for _ in reqs]
        states: list[list[torch.Tensor]] = [[] for _ in reqs]
        anchor = [r.output_ids[-1] for r in reqs]
        active = list(range(n))
        model = runner.model
        blocks_done = 0
        ph = self.phases
        if ph is not None:
            ph.start() if ph._t is None else ph.mark("accept+commit")
        st = self.stats
        st["window_rounds"] += 1
        st["window_reqs"] += n
        try:
            while active:
                pos = [start[i] + len(window[i]) for i in active]
                width = [min(b, limit[i] - len(window[i])) for i in active]
                for i, p in zip(active, pos):
                    reqs[i].kv_committed_len = p  # tentatively: this block's rows follow the kept window
                sub = [reqs[i] for i in active]
                if not sched._ensure(kv_needs(runner, sub, width)):
                    if not any(window):
                        return None  # not even the first blocks fit: the plain path retracts
                    break  # finish what loop 1 kept so far
                st["iterations"] += 1
                st["iteration_reqs"] += len(active)
                drafting = [k for k in range(len(active)) if width[k] >= 2 and pos[k] + b <= max_ctx]
                lens = [1] * len(active)  # rows of this block per request: the anchor and its candidates
                for k in drafting:
                    lens[k] = width[k]
                cand = None
                if drafting:
                    with _rng(f"lf.draft#{len(drafting)}"):
                        # [k, block - 1] on the device; a copy: the drafter graph's output lives in the pool
                        # that loop 1's graph shares
                        cand = self.drafter.draft(
                            [sub[k].req_pool_idx for k in drafting], [anchor[active[k]] for k in drafting],
                            [pos[k] for k in drafting], [start[active[k]] for k in drafting],
                        ).clone()
                    for k in drafting:
                        sub[k].spec_draft_blocks += 1
                if ph is not None:
                    ph.mark("draft")
                with _rng(f"lf.loop1#{len(sub)}"):
                    # loop 1's batch is built while the drafter runs; the candidates follow on the device
                    tokens = [[anchor[i]] + [0] * (m - 1) for i, m in zip(active, lens)]
                    fb = build_forward_batch(runner, ForwardMode.TARGET_VERIFY, sub, tokens, logits_mode="all")
                    assert fb is not None, "_ensure reserved the rows"
                    if drafting:
                        dst, src = [], []
                        for j, k in enumerate(drafting):
                            o = fb.extend_start_loc[k]
                            dst.extend(range(o + 1, o + lens[k]))
                            src.extend(range(j * (b - 1), j * (b - 1) + lens[k] - 1))
                        idx = h2d([dst, src], torch.int64, runner.device)
                        fb.input_ids[idx[0]] = cand.reshape(-1)[idx[1]]
                    h1 = model.early_hidden(runner.forward_loops(fb, 0, 1), fb)  # loop 1's LM-head input, every row
                    blocks_done += 1
                    last = blocks_done >= self.max_blocks  # this block closes every window
                    extendable = [not last and len(window[i]) + m < limit[i] for i, m in zip(active, lens)]
                    # one transfer for loop 1's predictions and the candidates
                    parts = ([model.compute_logits(h1).argmax(dim=-1)] if any(extendable) else []) + (
                        [cand.reshape(-1)] if drafting else [])
                    host = torch.cat(parts).tolist() if parts else []
                    rows = fb.num_tokens if any(extendable) else 0
                    predicted = host[:rows] if any(extendable) else None
                    blocks = [[anchor[i]] for i in active]
                    for j, k in enumerate(drafting):
                        o = rows + j * (b - 1)
                        blocks[k].extend(host[o : o + lens[k] - 1])
                with _rng("lf.decide"):
                    # loop 1's reading of each block: what it confirms (the anchor and candidates, then its
                    # own next token) and whether the window may grow behind that
                    verdict, off = [], 0
                    for k, i in enumerate(active):
                        w = len(blocks[k])
                        accepted, can = None, False
                        if extendable[k]:
                            accepted = self._shallow_accept(blocks[k], predicted[off : off + w])
                            can = not any(t in stops[i] for t in accepted) and pos[k] + len(accepted) + b <= max_ctx
                        verdict.append((accepted, can))
                        off += w
                    want = [k for k, (acc, can) in enumerate(verdict) if can and len(acc) - 1 >= self.min_match]
                    # another drafter pass and loop 1 cost about the same for one request as for all: grow
                    # only when enough of the round's requests would gain from it
                    grow = set(want) if want and len(want) >= self.min_active * n else set()
                    st["wanted_ext"] += len(want)
                    nxt, off = [], 0
                    for k, i in enumerate(active):
                        block, w = blocks[k], len(blocks[k])
                        accepted = verdict[k][0]
                        # a window that stops keeps its last block whole: deeper loops may accept more
                        keep = len(accepted) if k in grow else w
                        window[i].extend(block[:keep])
                        states[i].append(h1[off : off + keep])
                        if keep < w:
                            release_tail(runner, reqs[i], pos[k] + keep, pos[k] + w)
                        if k in grow:
                            anchor[i] = accepted[-1]
                            nxt.append(i)
                        off += w
                active = nxt
                if ph is not None:
                    ph.mark("loop 1")
            for r, s in zip(reqs, start):
                r.kv_committed_len = s
            st["deep_rows"] += sum(len(w) for w in window)
            st["deep_max_rows"] += max(len(w) for w in window)
            with _rng(f"lf.deep#{n}"):
                fb = forward_batch_over(runner, ForwardMode.TARGET_VERIFY, reqs, start, window)
                state = runner.forward_loops(fb, 1, depth, {"h": torch.cat([h for hs in states for h in hs], 0)})
                logits = model.compute_logits(model.coda(state, fb)).float()
            if ph is not None:
                ph.mark("finish")
        except BaseException:
            for r, s, w in zip(reqs, start, window):  # leave the requests as the round found them
                release_tail(runner, r, s, s + len(w))
                r.kv_committed_len = s
            raise
        finally:
            for r, s in zip(reqs, start):
                r.kv_committed_len = s
        return [w[1:] for w in window], logits
