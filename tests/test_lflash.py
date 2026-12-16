"""LFlash (speculative/lflash.py) on tiny Ouro models (CPU, float32): the drafter's
contract, loop-range execution, and losslessness of both verification modes with random
drafters (nothing accepted) and with oracle drafters (whole blocks and windows accepted)."""

import json

import pytest
import torch
from safetensors.torch import save_file

from conftest import ouro_config, random_prompts, strong_engine

PAGES = pytest.mark.parametrize("page_size", [1, 4])
# "lflash" as served (hierarchical rounds for a lone request, chosen per round; single-block
# rounds for batches) and "lflash_batched": every round hierarchical, batches included
MODES = pytest.mark.parametrize("mode", ["lflash_single", "lflash", "lflash_batched"])


def algo(mode: str) -> dict:
    if mode == "lflash_batched":
        return dict(speculative_algorithm="lflash", speculative_lflash_adaptive=False,
                    speculative_lflash_hierarchy_max_batch=1 << 10)
    return dict(speculative_algorithm=mode)


def make_drafter(tmp_path, cfg: dict, block: int = 4, memory_loop: int | None = None, seed: int = 0, **contract):
    """A random drafter checkpoint for ``cfg`` in the released layout."""
    g = torch.Generator().manual_seed(seed)
    hid, d = cfg["hidden_size"], cfg["head_dim"]
    q, kv = cfg["num_attention_heads"] * d, cfg["num_key_value_heads"] * d
    tensors = {}
    for i in range(cfg["num_hidden_layers"]):
        for name, rows, cols in (("q", q, hid), ("k", kv, hid), ("v", kv, hid), ("o", hid, q)):
            tensors[f"attentions.{i}.{name}_proj.weight"] = torch.randn(rows, cols, generator=g) * 0.3
    meta = {
        "format_version": 2,
        "contract": {
            "config": {"target_model": "tiny/ouro", "target_revision": "0" * 40,
                       "memory_loop": memory_loop or cfg["total_ut_steps"], "mask_token_id": 0, "block_size": block,
                       "dtype": "float32"},
            "mask_embedding": "frozen_target_lookup", "label_alignment": "same_position",
            "memory_prefix": "position < anchor", **contract,
        },
    }
    d = tmp_path / f"drafter_b{block}_s{seed}"
    d.mkdir(exist_ok=True)
    save_file(tensors, str(d / "drafter.safetensors"))
    (d / "metadata.json").write_text(json.dumps(meta))
    return str(d)


def _greedy(n=12, **kw):
    return {"max_new_tokens": n, "temperature": 0.0, "return_logprob": True, **kw}


def _assert_no_leak(engine):
    runner = engine.runner
    engine.scheduler.tree_cache.evict(1 << 30)
    assert runner.token_allocator.available_size() == runner.token_allocator.size
    assert runner.req_to_token_pool.available_size() == runner.req_to_token_pool.size


def _same(out, ref, atol=2e-4):
    assert [o["output_ids"] for o in out] == [o["output_ids"] for o in ref]
    for o, r in zip(out, ref):
        a, b = o["meta_info"]["output_token_logprobs"], r["meta_info"]["output_token_logprobs"]
        assert max(abs(x - y) for x, y in zip(a, b)) < atol


class Oracle:
    """Replaces the drafter's pass by the true continuation (from a reference run), wrong
    at every ``wrong_every``-th position past the prompt (0: never)."""

    def __init__(self, engine, prompts, ref, wrong_every=0):
        self.engine, self.block = engine, engine.scheduler.spec_worker.block
        self.full = {tuple(p): p + r["output_ids"] for p, r in zip(prompts, ref)}
        self.wrong_every = wrong_every
        self.calls = 0
        engine.scheduler.spec_worker.drafter.draft = self.draft

    def draft(self, rows, anchors, prefix, committed=None):
        self.calls += 1
        by_row = {r.req_pool_idx: r for r in self.engine.scheduler.running}
        out = []
        for row, anchor, pos in zip(rows, anchors, prefix):
            req = by_row[row]
            full = self.full[tuple(req.origin_input_ids)]
            assert pos >= len(req.fill_ids) or req.fill_ids[pos] == anchor  # a later block's anchor is loop 1's
            cands = []
            for p in range(pos + 1, pos + self.block):
                tok = full[p] if p < len(full) else 1
                if self.wrong_every and (p - len(req.origin_input_ids)) % self.wrong_every == self.wrong_every - 1:
                    tok = (tok + 1) % 90
                cands.append(tok)
            out.append(cands)
        return torch.tensor(out, dtype=torch.int64, device=self.engine.runner.device)


# -------------------------------------------------------------------- contract
def test_drafter_contract_is_checked(tmp_path):
    cfg = ouro_config()
    ok = make_drafter(tmp_path, cfg)
    strong_engine("ouro", cfg, speculative_algorithm="lflash", speculative_draft_model_path=ok)
    with pytest.raises(ValueError, match="speculative_draft_model_path"):
        strong_engine("ouro", cfg, speculative_algorithm="lflash")
    bad = make_drafter(tmp_path, cfg, seed=1, label_alignment="next_position")
    with pytest.raises(ValueError, match="label_alignment"):
        strong_engine("ouro", cfg, speculative_algorithm="lflash_single", speculative_draft_model_path=bad)
    deep = make_drafter(tmp_path, cfg, seed=2, memory_loop=cfg["total_ut_steps"] + 1)
    with pytest.raises(ValueError, match="KV of loop"):
        strong_engine("ouro", cfg, speculative_algorithm="lflash", speculative_draft_model_path=deep)
    other = make_drafter(tmp_path, ouro_config(num_hidden_layers=3), seed=3)
    with pytest.raises(ValueError, match="projections"):
        strong_engine("ouro", cfg, speculative_algorithm="lflash", speculative_draft_model_path=other)
    with pytest.raises(ValueError, match="per-loop KV"):
        strong_engine("ouro", cfg, speculative_algorithm="lflash", speculative_draft_model_path=ok, kv_policy="last_loop")


# ---------------------------------------------------------- loop-range execution
@PAGES
def test_loop_ranges_compose_to_the_full_program(page_size):
    """Loops [0, k) and then [k, R) from the returned state give the full run's logits and
    KV; the state after loop k is the LM-head input of a depth-k run."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req, build_forward_batch, forward_batch_over, release_req_kv
    from simpleloop.model_executor.forward_batch import ForwardMode

    engine = strong_engine("ouro", page_size=page_size)
    runner, model = engine.runner, engine.runner.model
    depth = runner.default_loops
    ids = random_prompts(1, 9, 9, seed=3)[0]

    def run(split):
        req = Req("r", list(ids), SamplingParams(), depth, runner.runtime.kv_policy)
        req.req_pool_idx = runner.req_to_token_pool.alloc()
        fb = build_forward_batch(runner, ForwardMode.EXTEND, [req], [list(ids)], logits_mode="all")
        try:
            if split is None:
                return runner.forward(fb).cpu(), None
            state = runner.forward_loops(fb, 0, split)
            early = model.compute_logits(model.early_hidden(state, fb)).float().cpu()
            fb2 = forward_batch_over(runner, ForwardMode.EXTEND, [req], [0], [list(ids)])
            state = runner.forward_loops(fb2, split, depth, {"h": state["h"].clone()})
            return model.compute_logits(model.coda(state, fb2)).float().cpu(), early
        finally:
            release_req_kv(runner, req, fb.out_cache_loc, fb)
            runner.req_to_token_pool.free(req.req_pool_idx)

    full, _ = run(None)
    for split in range(1, depth):
        got, early = run(split)
        assert torch.allclose(got, full, atol=1e-4)
        shallow = strong_engine("ouro", page_size=page_size, num_loops=split, max_loops=depth)
        from conftest import full_logits

        assert torch.allclose(early, full_logits(shallow, ids, split), atol=1e-4)
    _assert_no_leak(engine)


# ------------------------------------------------------------------ losslessness
@MODES
@PAGES
def test_random_drafter_is_lossless(tmp_path, mode, page_size):
    cfg = ouro_config()
    prompts = [[5, 6, 7, 8] * 4, [9, 10, 11] * 5, *random_prompts(2, 6, 14, seed=5)]
    ref = strong_engine("ouro", cfg).generate(input_ids=prompts, sampling_params=_greedy(14))
    spec = strong_engine("ouro", cfg, **algo(mode), page_size=page_size,
                         speculative_draft_model_path=make_drafter(tmp_path, cfg))
    out = spec.generate(input_ids=prompts, sampling_params=_greedy(14))
    _same(out, ref)
    assert all(o["meta_info"]["spec_verify_steps"] > 0 for o in out)
    assert spec.scheduler.spec_worker.drafter.passes > 0
    _assert_no_leak(spec)


@MODES
@PAGES
@pytest.mark.parametrize("block,wrong_every", [(4, 0), (4, 3), (8, 5), (16, 0), (16, 7)])
def test_oracle_drafter_accepts_blocks(tmp_path, mode, page_size, block, wrong_every):
    """True continuations are accepted whole (a block per round in single mode), corrupted
    ones up to the first wrong token; the output never changes."""
    cfg = ouro_config()
    prompts = random_prompts(3, 5, 12, seed=7)
    n_new = 37
    ref = strong_engine("ouro", cfg).generate(input_ids=prompts, sampling_params=_greedy(n_new))
    spec = strong_engine("ouro", cfg, **algo(mode), page_size=page_size,
                         speculative_draft_model_path=make_drafter(tmp_path, cfg, block=block))
    oracle = Oracle(spec, prompts, ref, wrong_every)
    out = spec.generate(input_ids=prompts, sampling_params=_greedy(n_new))
    _same(out, ref)
    assert oracle.calls > 0
    for o in out:
        steps, accepted = o["meta_info"]["spec_verify_steps"], o["meta_info"]["spec_accepted_tokens"]
        if wrong_every == 0 and mode == "lflash_single":
            assert steps == -(-(n_new - 1) // block)  # every round emits a whole block
        if wrong_every:
            assert steps > (n_new - 1) // max(block, wrong_every + 1)
        assert accepted > 0
    _assert_no_leak(spec)


@PAGES
def test_hierarchy_windows_span_blocks_when_loop1_agrees(tmp_path, page_size):
    """With a first loop that agrees with the target (forced here), one round verifies
    several blocks: the window grows while loop 1 confirms at least ``min_match``."""
    cfg = ouro_config()
    prompts = random_prompts(3, 5, 12, seed=11)
    n_new = 60
    ref = strong_engine("ouro", cfg).generate(input_ids=prompts, sampling_params=_greedy(n_new))
    spec = strong_engine("ouro", cfg, speculative_algorithm="lflash", page_size=page_size,
                         speculative_lflash_min_match=3, speculative_lflash_adaptive=False,
                         speculative_draft_model_path=make_drafter(tmp_path, cfg, block=8))
    oracle = Oracle(spec, prompts, ref, wrong_every=13)
    worker = spec.scheduler.spec_worker
    # loop 1 "predicts" what the final loop does: its reading of a block is the truth
    full = oracle.full

    def shallow_accept(block, predicted, _orig=worker._shallow_accept):
        return _orig(block, shallow_accept.truth.pop(0)[: len(block)])

    def draft(rows, anchors, prefix, committed=None, _orig=oracle.draft):
        by_row = {r.req_pool_idx: r for r in spec.scheduler.running}
        shallow_accept.truth = getattr(shallow_accept, "truth", [])
        for row, pos in zip(rows, prefix):
            f = full[tuple(by_row[row].origin_input_ids)]
            shallow_accept.truth.append([f[p] if p < len(f) else 1 for p in range(pos + 1, pos + 1 + worker.block)])
        return _orig(rows, anchors, prefix, committed)

    worker.drafter.draft = draft
    worker._shallow_accept = shallow_accept
    out = spec.generate(input_ids=prompts[:1], sampling_params=_greedy(n_new))
    _same(out, ref[:1])
    meta = out[0]["meta_info"]
    # 13-token runs of correct candidates: windows of two blocks, more than a block per round
    assert meta["spec_accepted_tokens"] / meta["spec_verify_steps"] > worker.block
    _assert_no_leak(spec)


@MODES
@PAGES
def test_stop_tokens_budget_and_context_edges(tmp_path, mode, page_size):
    cfg = ouro_config()
    prompts = random_prompts(4, 5, 12, seed=13)
    base = strong_engine("ouro", cfg).generate(input_ids=prompts, sampling_params=_greedy(30))
    stop = [o["output_ids"][9] for o in base]  # a token each request produces mid-block
    for kw in ({"max_context_len": 40}, {}):
        for n_new, stops in ((1, None), (2, None), (5, None), (30, stop)):
            params = [_greedy(n_new, **({"stop_token_ids": [s]} if stops else {})) for s in (stops or [0] * 4)]
            ref = strong_engine("ouro", cfg, **kw).generate(input_ids=prompts, sampling_params=params)
            spec = strong_engine("ouro", cfg, **algo(mode), page_size=page_size,
                                 speculative_draft_model_path=make_drafter(tmp_path, cfg, block=8), **kw)
            Oracle(spec, prompts, base)
            out = spec.generate(input_ids=prompts, sampling_params=params)
            _same(out, ref)
            assert [o["meta_info"]["finish_reason"] for o in out] == [o["meta_info"]["finish_reason"] for o in ref]
            _assert_no_leak(spec)


@MODES
def test_prefix_cache_and_small_pool(tmp_path, mode):
    """Shared prompts hit the prefix cache and a small KV pool retracts; outputs stay AR's."""
    cfg = ouro_config()
    prompts = [[3, 4, 5, 6, 7, 8, 9, 10] * 3 + [i] for i in range(4)]
    ref = strong_engine("ouro", cfg).generate(input_ids=prompts, sampling_params=_greedy(20))
    spec = strong_engine("ouro", cfg, **algo(mode), max_total_tokens=150,
                         speculative_draft_model_path=make_drafter(tmp_path, cfg, block=8))
    Oracle(spec, prompts, ref, wrong_every=6)
    out = spec.generate(input_ids=prompts, sampling_params=_greedy(20))
    _same(out, ref)
    again = spec.generate(input_ids=prompts, sampling_params=_greedy(20))
    _same(again, ref)
    assert sum(o["meta_info"]["cached_tokens"] for o in again) > 0
    _assert_no_leak(spec)


@pytest.mark.parametrize("mode", ["lflash_single", "lflash"])
@PAGES
def test_refill_prompts_ride_in_the_verification_forward(tmp_path, mode, page_size):
    """Requests admitted while others decode: their prompts (one to four blocks long) are computed
    inside the round's verification forward, with no prefill forward of their own; outputs stay
    AR's, also for a request that ends at its first token. With the switch off every prompt gets
    a prefill forward."""
    cfg = ouro_config()
    prompts = random_prompts(7, 5, 30, seed=51)
    params = [_greedy(n) for n in (6, 18, 9, 30, 1, 12, 24)]  # staggered ends
    ref = strong_engine("ouro", cfg).generate(input_ids=prompts, sampling_params=params)
    for fold in (True, False):
        spec = strong_engine("ouro", cfg, **algo(mode), page_size=page_size, max_running_requests=2,
                             speculative_lflash_fold_prefill=fold,
                             speculative_draft_model_path=make_drafter(tmp_path, cfg, block=8))
        Oracle(spec, prompts, ref, wrong_every=7)
        prefilled = []

        def run_prefill(reqs, chunks, _orig=spec.scheduler._run_prefill, **kw):
            prefilled.append(len(reqs))
            return _orig(reqs, chunks, **kw)

        spec.scheduler._run_prefill = run_prefill
        out = spec.generate(input_ids=prompts, sampling_params=params)
        _same(out, ref)
        assert [o["meta_info"]["finish_reason"] for o in out] == [o["meta_info"]["finish_reason"] for o in ref]
        folded = spec.scheduler.spec_worker.stats["folded_prefills"]
        assert folded + sum(prefilled) == len(prompts)
        assert folded >= 3 if fold else folded == 0
        _assert_no_leak(spec)


def test_folded_prefill_takes_prefix_cache_hits(tmp_path):
    """A prompt whose prefix is cached rides in the verification forward from its first uncached token."""
    cfg = ouro_config()
    prompts = [[3, 4, 5, 6, 7, 8, 9, 10] * 3 + [i, i + 1] for i in range(6)]
    params = [_greedy(n) for n in (5, 14, 9, 20, 7, 16)]  # staggered ends: a slot frees while the other decodes
    ref = strong_engine("ouro", cfg).generate(input_ids=prompts, sampling_params=params)
    spec = strong_engine("ouro", cfg, speculative_algorithm="lflash_single", max_running_requests=2,
                         speculative_draft_model_path=make_drafter(tmp_path, cfg, block=8))
    Oracle(spec, prompts, ref, wrong_every=6)
    out = spec.generate(input_ids=prompts, sampling_params=params)
    _same(out, ref)
    assert spec.scheduler.spec_worker.stats["folded_prefills"] > 0
    assert sum(o["meta_info"]["cached_tokens"] for o in out) > 0
    _assert_no_leak(spec)


def test_chunked_prompts_keep_their_own_prefill(tmp_path):
    """A prompt longer than a prefill chunk is not folded (it takes several forwards)."""
    cfg = ouro_config()
    prompts = random_prompts(5, 20, 40, seed=57)
    ref = strong_engine("ouro", cfg).generate(input_ids=prompts, sampling_params=_greedy(10))
    spec = strong_engine("ouro", cfg, speculative_algorithm="lflash_single", max_running_requests=2, chunked_prefill_size=16,
                         speculative_draft_model_path=make_drafter(tmp_path, cfg, block=8))
    Oracle(spec, prompts, ref, wrong_every=5)
    _same(spec.generate(input_ids=prompts, sampling_params=_greedy(10)), ref)
    assert spec.scheduler.spec_worker.stats["folded_prefills"] == 0
    _assert_no_leak(spec)


# ------------------------------------------------------------------ CUDA kernels
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("splits", [1, 4, 16])
@pytest.mark.parametrize("has_shallow", [False, True])
def test_block_attention_matches_reference(dtype, splits, has_shallow):
    """The Triton attention of the drafter against the PyTorch one: prefixes from empty to
    several tiles per split, GQA, a loop-1 window behind the committed prefix."""
    from simpleloop.kernels.lflash_triton import block_attention
    from simpleloop.speculative.lflash import segmented_attention_reference

    g = torch.Generator(device="cuda").manual_seed(splits + 10 * has_shallow)
    heads, kv_heads, d, block, ctx = 8, 4, 32, 16, 1200
    prefix = [0, 1, 63, 64, 65, 300, 1100]
    committed = [0, 0, 40, 64, 1, 277, 1000] if has_shallow else prefix
    n = len(prefix)
    pool_rows = 4096
    mem = tuple((torch.randn(pool_rows, kv_heads, d, device="cuda", generator=g)).to(dtype) for _ in range(2))
    sh = tuple((torch.randn(pool_rows, kv_heads, d, device="cuda", generator=g)).to(dtype) for _ in range(2))
    table = torch.stack([torch.randperm(pool_rows, device="cuda", generator=g)[:ctx] for _ in range(n + 2)])
    rows = [5, 0, 3, 8, 1, 2, 7]
    q = (torch.randn(n * block, heads * d, device="cuda", generator=g) * 0.6).to(dtype)
    k = torch.randn(n * block, kv_heads * d, device="cuda", generator=g).to(dtype)
    v = torch.randn(n * block, kv_heads * d, device="cuda", generator=g).to(dtype)
    dev = lambda x: torch.tensor(x, dtype=torch.int64, device="cuda")  # noqa: E731
    got = block_attention(q, k, v, mem, sh, table, dev(rows), dev(committed), dev(prefix), heads, kv_heads, block,
                          d**-0.5, splits, has_shallow).float()
    ref = segmented_attention_reference(q.float(), k.float(), v.float(), [t.float() for t in mem], [t.float() for t in sh],
                                        table, rows, committed, prefix, heads, kv_heads, d**-0.5)
    tol = 3e-2 if dtype == torch.bfloat16 else 2e-4  # bf16: the kernel rounds the weights to bf16 before p.v
    assert float((got - ref).abs().max()) < tol * float(ref.abs().max())


@cuda
@MODES
def test_cuda_lflash_is_lossless(tmp_path, mode):
    """The fused drafter pass (bf16, blocks of 16) inside the engine: outputs equal AR's."""
    cfg = ouro_config(total_ut_steps=4)
    prompts = random_prompts(3, 5, 30, seed=21)
    kw = dict(device="cuda", dtype="float32")  # float32: token equality is exact up to kernel order
    ref = strong_engine("ouro", cfg, **kw).generate(input_ids=prompts, sampling_params=_greedy(40))
    spec = strong_engine("ouro", cfg, **algo(mode), **kw,
                         speculative_draft_model_path=make_drafter(tmp_path, cfg, block=16))
    assert spec.scheduler.spec_worker.drafter.fused
    out = spec.generate(input_ids=prompts, sampling_params=_greedy(40))
    _same(out, ref, atol=2e-3)
    oracle = Oracle(spec, prompts, ref, wrong_every=9)
    _same(spec.generate(input_ids=prompts, sampling_params=_greedy(40)), ref, atol=2e-3)
    assert oracle.calls > 0
    _assert_no_leak(spec)


def test_mode_chooser_runs_the_faster_round_type_and_keeps_checking():
    from simpleloop.speculative.lflash import ModeChooser

    c = ModeChooser()
    for _ in range(c.MIN_SAMPLES):  # until both have samples the types alternate
        assert c.pick(4) == "hierarchy"
        c.record(4, "hierarchy", 100, 1.0)
        assert c.pick(4) == "single"
        c.record(4, "single", 300, 1.0)
    picks = [c.pick(4) for _ in range(64)]
    assert picks.count("single") > 56 and picks.count("hierarchy") >= 3  # exploration
    assert c.pick(1) == "hierarchy"  # another load level is measured on its own
    for _ in range(c.WINDOW):  # the hierarchy becomes faster: the window forgets the old rounds
        c.record(4, "hierarchy", 900, 1.0)
    assert [c.pick(4) for _ in range(8)].count("hierarchy") >= 7


@pytest.mark.parametrize("adaptive", [False, True])
def test_hierarchy_modes_are_lossless_with_the_chooser(tmp_path, adaptive):
    cfg = ouro_config()
    prompts = random_prompts(5, 5, 14, seed=31)
    ref = strong_engine("ouro", cfg).generate(input_ids=prompts, sampling_params=_greedy(30))
    spec = strong_engine("ouro", cfg, speculative_algorithm="lflash", speculative_lflash_adaptive=adaptive,
                         speculative_lflash_hierarchy_max_batch=1 << 10, speculative_lflash_adaptive_max_batch=1 << 10,
                         speculative_draft_model_path=make_drafter(tmp_path, cfg, block=8))
    Oracle(spec, prompts, ref, wrong_every=10)
    _same(spec.generate(input_ids=prompts, sampling_params=_greedy(30)), ref)
    chooser = spec.scheduler.spec_worker.chooser
    if adaptive:
        assert chooser.picked["hierarchy"] > 0 and chooser.picked["single"] > 0
        assert max(chooser.rounds) > 1  # batches were measured too
    else:
        assert chooser is None
    _assert_no_leak(spec)


def test_batches_run_single_block_rounds_by_default(tmp_path):
    """``lflash`` as served: a batch of several requests runs single-block rounds; the
    chooser decides only for a lone request (where windows can pay)."""
    cfg = ouro_config()
    prompts = random_prompts(4, 5, 14, seed=33)
    params = [_greedy(n) for n in (8, 16, 24, 48)]  # staggered ends: the last request runs alone
    ref = strong_engine("ouro", cfg).generate(input_ids=prompts, sampling_params=params)
    spec = strong_engine("ouro", cfg, speculative_algorithm="lflash",
                         speculative_draft_model_path=make_drafter(tmp_path, cfg, block=8))
    worker = spec.scheduler.spec_worker
    assert (worker.hierarchy_max_batch, worker.adaptive_max_batch, worker.min_active) == (1, 1, 0.75)
    Oracle(spec, prompts, ref, wrong_every=10)
    sizes = []

    def single_round(sched, reqs, _orig=worker._single_round):
        sizes.append(len(reqs))
        return _orig(sched, reqs)

    worker._single_round = single_round
    _same(spec.generate(input_ids=prompts, sampling_params=params), ref)
    assert max(sizes) > 1  # batches: single-block rounds
    assert set(worker.chooser.rounds) == {1}  # the chooser saw lone requests only
    assert worker.chooser.picked["hierarchy"] > 0
    _assert_no_leak(spec)


def test_pairs_run_hierarchical_rounds_when_asked(tmp_path):
    """``speculative_lflash_hierarchy_max_batch=2``: a pair runs hierarchical rounds (the chooser
    still decides only for a lone request), bigger batches single-block ones."""
    cfg = ouro_config()
    prompts = random_prompts(4, 5, 14, seed=33)
    params = [_greedy(n) for n in (8, 16, 24, 48)]  # staggered ends: a pair, then the last request alone
    ref = strong_engine("ouro", cfg).generate(input_ids=prompts, sampling_params=params)
    spec = strong_engine("ouro", cfg, speculative_algorithm="lflash", speculative_lflash_hierarchy_max_batch=2,
                         speculative_draft_model_path=make_drafter(tmp_path, cfg, block=8))
    worker = spec.scheduler.spec_worker
    Oracle(spec, prompts, ref, wrong_every=10)
    single, window = [], []

    def single_round(sched, reqs, _orig=worker._single_round):
        single.append(len(reqs))
        return _orig(sched, reqs)

    def window_round(sched, reqs, depth, _orig=worker._window_round):
        window.append(len(reqs))
        return _orig(sched, reqs, depth)

    worker._single_round, worker._window_round = single_round, window_round
    _same(spec.generate(input_ids=prompts, sampling_params=params), ref)
    assert max(single) > 2 and max(window) == 2
    assert set(worker.chooser.rounds) == {1}
    _assert_no_leak(spec)


@cuda
def test_startup_captured_drafter_graphs_match_first_use(tmp_path):
    """Drafter graphs captured at start-up (engine construction, autograd on) and on first use give the
    same candidates, and neither recorded the reference ops that autograd mode falls back to."""
    from torch.profiler import ProfilerActivity, profile

    from simpleloop.speculative import lflash

    # bf16 on the graph backends (FlashInfer, trtllm): they take head_dim 64, not the suite's 16
    cfg = ouro_config(total_ut_steps=4, hidden_size=256, intermediate_size=512, head_dim=64)
    drafter = make_drafter(tmp_path, cfg, block=16)
    prompts = random_prompts(2, 20, 30, seed=41)
    outs = []
    for startup in (False, True):
        lflash.CAPTURE_AT_STARTUP = startup
        try:
            eng = strong_engine("ouro", cfg, device="cuda", dtype="bfloat16", speculative_algorithm="lflash_single",
                                speculative_draft_model_path=drafter)
        finally:
            lflash.CAPTURE_AT_STARTUP = True
        outs.append(eng.generate(input_ids=prompts, sampling_params=_greedy(24)))
        dr = eng.scheduler.spec_worker.drafter
        assert dr.graphs
        row = eng.runner.req_to_token_pool.dummy_row
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            dr.draft([row], [1], [0])
            torch.cuda.synchronize()
        names = " ".join(e.key for e in prof.key_averages())
        assert "MeanOps" not in names and "pow_tensor_scalar" not in names, names[:400]
    assert [o["output_ids"] for o in outs[0]] == [o["output_ids"] for o in outs[1]]
