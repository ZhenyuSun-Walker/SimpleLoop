"""Unit tests for loop declarations, cache layouts and the radix cache."""

import pytest
import torch

from simpleloop.loop.cache_layout import KVSlotSpec, build_layout
from simpleloop.loop.spec import LAST_LOOP, PER_LOOP, LoopSpec
from simpleloop.mem_cache.memory_pool import ReqToTokenPool, TokenToKVPoolAllocator
from simpleloop.mem_cache.radix_cache import RadixCache


def test_loop_spec_ranges():
    spec = LoopSpec(default_loops=2, min_loops=1, max_loops=4, kv_policies=(PER_LOOP, LAST_LOOP))
    assert spec.check_loops(3) == 3
    with pytest.raises(ValueError):
        spec.check_loops(5)
    assert spec.check_loops(5, allow_untrained=True) == 5
    with pytest.raises(ValueError):
        spec.check_kv_policy("shared_first")
    assert LoopSpec.fixed(2).min_loops == LoopSpec.fixed(2).max_loops == 2


def test_build_layout_policies():
    slots = {i: KVSlotSpec(2, 16) for i in range(4)}
    per = build_layout(PER_LOOP, slots, looped_layers=[1, 2], max_loops=3)
    # 2 non-looped layers once + 2 looped layers x 3 loops
    assert per.num_slots == 2 + 2 * 3
    assert len({per.slot(1, r) for r in range(3)}) == 3
    assert per.slot(0) != per.slot(3)
    # loop-major order: all loop-0 slots come first
    assert max(per.slot(i, 0) for i in range(4)) < min(per.slot(1, 1), per.slot(2, 1))

    last = build_layout(LAST_LOOP, slots, looped_layers=[1, 2], max_loops=3)
    assert last.num_slots == 4
    assert last.slot(1, 0) == last.slot(1, 2)
    with pytest.raises(KeyError):
        per.slot(0, 1)  # prelude layers are only visited at loop 0
    assert per.bytes_per_token(2) == 8 * 2 * 2 * 16 * 2


def _cache(size=64):
    pool = ReqToTokenPool(4, 128, torch.device("cpu"))
    alloc = TokenToKVPoolAllocator(size, torch.device("cpu"))
    return RadixCache(pool, alloc), alloc


def test_no_prefix_cache_batched_release_matches_per_request():
    """NoPrefixCache.cache_finished_reqs (the requests that end with their prefill): every allocator's free list
    and the request rows as from cache_finished_req request by request, windows partly trimmed."""
    from types import SimpleNamespace

    from simpleloop.mem_cache.radix_cache import NoPrefixCache

    def run(batched):
        pool = ReqToTokenPool(4, 64, torch.device("cpu"), num_families=3)
        allocs = [TokenToKVPoolAllocator(256, torch.device("cpu")) for _ in range(3)]
        cache = NoPrefixCache(pool, allocs[0], allocators=allocs, windows=[None, 8, 4])
        reqs = []
        for n, start in ((20, 0), (5, 0), (33, 26)):  # the third's window rows below 26 are gone already
            r = SimpleNamespace(req_pool_idx=pool.alloc(), kv_committed_len=n, prefix_indices=None)
            cache._init_windows(r, 0)
            for g in range(3):
                pool.tables[g][r.req_pool_idx, :n] = allocs[g].alloc(n)
            for g in (1, 2):
                cache._free_req_rows(r, g, 0, start)
                r.win_start[g] = start
            reqs.append(r)
        if batched:
            cache.cache_finished_reqs(reqs)
        else:
            for r in reqs:
                cache.cache_finished_req(r)
        return [a.free_slots.tolist() for a in allocs], sorted(pool.free_slots), [r.win_start for r in reqs]

    assert run(True) == run(False)


def test_radix_match_split_and_namespaces():
    cache, alloc = _cache()
    v = alloc.alloc(6)
    assert cache.insert("d2", [1, 2, 3, 4, 5, 6], v) == 0
    idx, node = cache.match_prefix("d2", [1, 2, 3, 9])
    assert idx.tolist() == v[:3].tolist()  # split at the divergence
    assert cache.match_prefix("d3", [1, 2, 3])[0].numel() == 0  # other depth: no hit
    assert cache.insert("d2", [1, 2, 3, 7], torch.tensor([90, 91, 92, 93])) == 3
    assert cache.total_size() == 7


def test_radix_peek_matches_without_touching_the_tree():
    """peek_prefix_len: what match_prefix would return, with no node split (the scheduler asks
    it for every waiting request every round)."""
    cache, alloc = _cache()
    cache.insert("ns", [1, 2, 3, 4, 5, 6], alloc.alloc(6))
    cache.insert("ns", [1, 2, 3, 7, 8], torch.tensor([50, 51, 52, 53, 54]))  # splits at 3

    def nodes(n):
        return 1 + sum(nodes(c) for c in n.children.values())

    before = nodes(cache.roots["ns"])
    for key in ([1, 2, 3, 4, 5, 6, 9], [1, 2, 3, 7], [1, 2, 9], [1, 2, 3, 4, 5], [9], []):
        assert cache.peek_prefix_len("ns", key) == _common(cache, key), key
    assert cache.peek_prefix_len("other", [1, 2, 3]) == 0 and "other" not in cache.roots
    assert nodes(cache.roots["ns"]) == before  # [1, 2, 3, 4, 5] ends inside a node: not split


def _common(cache, key):
    """The longest prefix of ``key`` the tree holds, by brute force."""
    return max(n for n in range(len(key) + 1) if _is_prefix(cache.roots["ns"], key[:n]))


def _is_prefix(node, key):
    """Whether ``key`` is a prefix of some root-to-node token string below ``node``."""
    if not key:
        return True
    for child in node.children.values():
        k = child.key
        m = min(len(k), len(key))
        if list(k[:m]) == list(key[:m]) and (len(key) <= len(k) or _is_prefix(child, key[len(k):])):
            return True
    return False


def test_radix_lock_and_evict():
    cache, alloc = _cache()
    a, b = alloc.alloc(4), alloc.alloc(4)
    cache.insert("ns", [1, 2, 3, 4], a)
    cache.insert("ns", [5, 6, 7, 8], b)
    _, node = cache.match_prefix("ns", [1, 2, 3, 4])
    cache.inc_lock_ref(node)
    assert cache.evictable_size() == 4
    free_before = alloc.available_size()
    cache.evict(100)
    assert alloc.available_size() == free_before + 4  # only the unlocked branch
    assert cache.match_prefix("ns", [1, 2, 3, 4])[0].numel() == 4
    cache.dec_lock_ref(node)
    cache.evict(100)
    assert cache.total_size() == 0


def test_token_allocator_hands_out_16_byte_aligned_slots():
    """Kernels reading slot tensors specialize on 16-byte pointer alignment: a view at an
    odd offset into the free list would compile a second variant mid-serving."""
    alloc = TokenToKVPoolAllocator(64, torch.device("cpu"))
    a, b, c = alloc.alloc(3), alloc.alloc(5), alloc.alloc(2)
    for t in (a, b, c):
        assert t.data_ptr() % 16 == 0
    assert a.tolist() == [1, 2, 3] and b.tolist() == [4, 5, 6, 7, 8] and c.tolist() == [9, 10]
    assert alloc.available_size() == 64 - 10


def test_pad_rows_aligns_every_row():
    from simpleloop.utils.device import pad_rows

    assert pad_rows([[1, 2, 3], [4, 5, 6]], 4) == [[1, 2, 3, 0], [4, 5, 6, 0]]
    assert pad_rows([[1, 2], [3]], 2) == [[1, 2], [3, 0]]
    rows = torch.tensor(pad_rows([[1, 2, 3]] * 5, 4), dtype=torch.int32)[:, :3]
    assert all(rows[k].data_ptr() % 16 == 0 for k in range(5))


def test_paged_allocator_keeps_pages_contiguous_per_request():
    """Paged kernels read a request's KV through ``req_to_token[row, ::P] // P``: every
    page must hold consecutive positions of one request, also after prefix-cache hits,
    chunked prefill and decode across page boundaries."""
    from conftest import random_prompts, strong_engine
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    p = 4
    engine = strong_engine("ouro", page_size=p, chunked_prefill_size=7)
    sch, runner = engine.scheduler, engine.runner
    base = random_prompts(1, 13, 13, seed=1)[0]
    engine.generate(input_ids=base, sampling_params={"max_new_tokens": 3, "temperature": 0.0})  # cache a prefix
    prompts = [base + [5, 6], base[:9] + [7] * 6, random_prompts(1, 11, 11, seed=2)[0]]
    reqs = [Req(f"r{i}", ids, SamplingParams(max_new_tokens=9, temperature=0.0), runner.default_loops,
                runner.runtime.kv_policy) for i, ids in enumerate(prompts)]
    for r in reqs:
        sch.add_request(r)
    seen_hit = False
    for _ in range(12):
        sch.step()
        for r in sch.running:
            n = r.kv_committed_len
            row = runner.req_to_token_pool.req_to_token[r.req_pool_idx, :n].cpu()
            pos = torch.arange(n)
            assert torch.equal(row // p, torch.tensor(r.kv_pages)[pos // p]), r.rid
            assert torch.equal(row % p, pos % p), r.rid
            assert len(r.prefix_indices) % p == 0
            seen_hit |= len(r.prefix_indices) > 0
    assert seen_hit, "no request hit the prefix cache"
    sch.abort(list(sch.running))


def test_default_context_is_what_the_checkpoint_declares():
    """``max_context_len`` left unset (round 8): the smallest of vLLM's context keys on the config and its
    ``text_config`` (Inkling 2 Mini declares only ``text_config.model_max_length``), at most the model class's cap
    (131072 by default, none for Inkling 2 Mini); 8192 when none is declared."""
    from simpleloop.model_executor.model_runner import declared_context_len, default_context_len
    from simpleloop.utils.hf_config import HFConfig

    assert default_context_len(HFConfig({"max_position_embeddings": 262144})) == 131072  # (the default cap)
    assert default_context_len(HFConfig({"max_position_embeddings": 262144}), None) == 262144
    assert default_context_len(HFConfig({"text_config": {"model_max_length": 1048576}}), None) == 1048576
    assert declared_context_len(HFConfig({"max_position_embeddings": 65536, "text_config": {"seq_length": 32768}})) == 32768
    assert declared_context_len(HFConfig({"vocab_size": 10, "text_config": None})) is None
    assert default_context_len(HFConfig({})) == 8192


# ------------------------------------------------------ CUDA graphs' static index tables (sizes only: CPU)
def _index_backend(cls, windows):
    """A token-level attention backend with only what its graph tables' sizing reads (no FlashInfer, no GPU)."""
    b = object.__new__(cls)
    b.device, b.windows = torch.device("cpu"), list(windows)
    b.pool_tokens = 50_000  # (what round 8's merge bounded the full-attention table by)
    return b


@pytest.mark.parametrize("name", ["flashinfer", "rel_bias"])
def test_decode_graph_index_tables_take_shared_prefixes(name):
    """Requests behind one cached prefix each have an index entry per position of it, so a decode batch's entries can
    outnumber the KV pool's tokens: a decode graph's full-attention table is sized for ``max_bs`` requests at the
    context length (round 8's merge bounded it by the pool: such batches decoded eagerly), at most
    ``GRAPH_INDEX_MAX_ENTRIES`` (Inkling 2 Mini's 1M positions), with an entry more per graph slot for padding rows."""
    from simpleloop.attention.flashinfer_backend import FlashInferAttnBackend
    from simpleloop.attention.rel_bias_backend import RelBiasAttnBackend

    b = _index_backend(FlashInferAttnBackend if name == "flashinfer" else RelBiasAttnBackend, (None, 512))
    b.init_cuda_graph_state(64, 8192)
    # 64 requests behind a 2048-token prefix with 552 tokens of their own: 37k tokens of KV, 166k index entries
    assert b.cuda_graph_fits([2600] * 64) and not b.cuda_graph_fits([8192] * 64 + [1])
    table = b.cg_indices if name == "flashinfer" else b.cg["indices"]
    assert table[None].numel() == 64 * 8192 + 64 and table[512].numel() == 64 * 512 + 64
    from simpleloop.attention.base import GRAPH_INDEX_MAX_ENTRIES, graph_index_capacity

    assert graph_index_capacity(256, 1 << 20, None) == GRAPH_INDEX_MAX_ENTRIES == 256 * 131072
    assert graph_index_capacity(256, 1 << 20, 1024) == 256 * 1024
    assert graph_index_capacity(4, 1 << 26, None) == 1 << 26  # (one request at the context length, always)


def test_flashinfer_mixed_graphs_reserve_a_request_for_the_prompt(monkeypatch):
    """The prompt part of a FlashInfer mixed graph's index tables holds a request's worth (the context length, at most
    the window) and a chunk, whatever the KV pool's size; ``mixed_graph_fits`` checks what the prompt reads of its
    prefix against it, and ``_tables`` refuses to fill past a static table (its Triton kernel checks no bounds)."""
    import sys
    import types

    from simpleloop.attention.flashinfer_backend import FlashInferAttnBackend

    b = _index_backend(FlashInferAttnBackend, (None, 512))
    b.pool_tokens, b.mixed_attn = 8192, "split"
    b.init_cuda_graph_state(256, 16384)
    b.init_mixed_graph_state(1024)
    assert b.mx_indices[None].numel() == 16384 + 1024 and b.mx_indices[512].numel() == 512 + 1024
    # a 1024-token prompt riding as 3 chunks of 342 (bucket 384): the third behind 684 tokens
    assert b.mixed_graph_fits(384, [100] * 8, 684) and b.mixed_graph_fits(1024, [100] * 8, 16384)
    assert not b.mixed_graph_fits(1024, [100] * 8, 16385) and not b.mixed_graph_fits(64, [16384] * 300)
    filled = []
    fake = types.ModuleType("simpleloop.kernels.triton_ops")
    fake.fill_kv_indices = lambda table, req, start, lens, ptr, dst, max_len=None: filled.append(dst.numel())
    monkeypatch.setitem(sys.modules, "simpleloop.kernels.triton_ops", fake)
    b.tables = {w: torch.zeros(4, 32768, dtype=torch.int64) for w in b.windows}
    b._tables([1], [684 + 384], [684], out=b.mx_indices)
    assert filled == [684 + 384, 511 + 384]
    with pytest.raises(AssertionError):
        b._tables([1], [16384 + 1024 + 1], [0], out=b.mx_indices)


def test_decode_past_the_graph_bound_is_counted_and_logged(caplog):
    """A decode batch that the graphs' KV bounds leave to an eager forward is counted (``eager_over_bound``) and the
    first one logged: eager looped decode costs 5-20x a graph step, which a benchmark should show."""
    from types import SimpleNamespace

    from simpleloop.model_executor.cuda_graph_runner import CudaGraphRunner
    from simpleloop.model_executor.forward_batch import ForwardMode

    gr = object.__new__(CudaGraphRunner)
    gr.max_bs, gr.depth, gr.eager_over_bound = 8, None, 0
    gr.backend = SimpleNamespace(cuda_graph_fits=lambda lens: sum(lens) <= 100)

    def fb(lens, loops=None):
        return SimpleNamespace(forward_mode=ForwardMode.DECODE, logits_mode="last", batch_size=len(lens), seq_lens=lens,
                               num_loops=loops or [2] * len(lens))

    with caplog.at_level("WARNING"):
        assert gr.can_run(fb([50, 50]))
        assert not gr.can_run(fb([60, 50])) and not gr.can_run(fb([70, 50]))
        assert not gr.can_run(fb([10, 10], [3, 2]))  # (mixed depths without depth graphs: not a bound)
        assert not gr.can_run(fb([1] * 9))  # (past the largest graph: not a bound)
    assert gr.eager_over_bound == 2 and caplog.text.count("runs eagerly") == 1


def test_startup_captures_of_other_depths_follow_the_rule(monkeypatch, caplog):
    """``cuda_graph_other_depths``: None captures the other depths' graphs at start-up for a trained range of at most 4
    depths, not with ``allow_untrained_loop_config`` (any depth from 1), for more depths or for a model whose graphs are
    costly to capture (``coarse_graph_buckets``); True / False as given, ``cuda_graph_all_depths`` implies it. Nothing
    with a layer split, tensor parallelism, ``SIMPLELOOP_DEPTH_GRAPHS=0`` or speculative decoding, where a set
    argument logs one warning naming the reason; nothing where every request runs one depth."""
    from types import SimpleNamespace

    from simpleloop.config.server_args import ServerArgs
    from simpleloop.model_executor.depth_graph import startup_other_depths

    def runner(lo=1, hi=4, default=2, coarse=False, split=None, tp=None, **kw):
        return SimpleNamespace(args=ServerArgs(model_path="m", **kw), loop_spec=LoopSpec(default, lo, hi),
                               max_loops=hi, default_loops=default, model=SimpleNamespace(coarse_graph_buckets=coarse),
                               split=split, tp=tp)

    with caplog.at_level("INFO"):
        assert startup_other_depths(runner())  # (Ouro-1.4B, Dory with max_loops 4: depths 1-4)
        assert startup_other_depths(runner(lo=3, hi=4, default=4))
        assert not startup_other_depths(runner(hi=5))
        assert startup_other_depths(runner(hi=5, cuda_graph_other_depths=True))
        assert not startup_other_depths(runner(lo=3, hi=4, default=4, allow_untrained_loop_config=True))
        assert not startup_other_depths(runner(coarse=True))
        assert not startup_other_depths(runner(cuda_graph_other_depths=False))
        assert startup_other_depths(runner(cuda_graph_other_depths=False, cuda_graph_all_depths=True))
        assert startup_other_depths(runner(coarse=True, cuda_graph_all_depths=True))
    assert "cuda_graph_other_depths=True captures them" in caplog.text and "WARNING" not in caplog.text
    for blocked, reason in ((dict(split=object()), "a layer split"), (dict(tp=object()), "tensor parallelism"),
                            (dict(speculative_algorithm="ngram"), "speculative decoding"), ({}, "SIMPLELOOP_DEPTH_GRAPHS=0")):
        if not blocked:
            monkeypatch.setenv("SIMPLELOOP_DEPTH_GRAPHS", "0")
        caplog.clear()
        with caplog.at_level("WARNING"):
            assert not startup_other_depths(runner(**blocked))  # (nothing asked: no warning)
            assert not startup_other_depths(runner(cuda_graph_all_depths=True, **blocked))
        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        assert len(warnings) == 1 and reason in warnings[0].getMessage(), (reason, caplog.text)
        assert "cuda_graph_all_depths=True does nothing" in warnings[0].getMessage()
    monkeypatch.delenv("SIMPLELOOP_DEPTH_GRAPHS")
    caplog.clear()
    with caplog.at_level("INFO"):
        assert not startup_other_depths(runner(lo=2, hi=2, default=2, cuda_graph_all_depths=True))  # (one depth)
    assert not caplog.records
