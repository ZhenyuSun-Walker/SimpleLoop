"""``num_loops="auto"``: the request-level depth head (loop/depth_head.py, Scheduler._run_auto), on the tiny
models with strong random weights (CPU, float32).

Oracle: an automatic-depth request equals a fixed-depth request at the depth the head chose (its prefill
runs pass 1, the head, then passes 2..k*: the same KV and logits as a prefill at k*), computed by a separate
engine without a head."""

import json
import os

import pytest
import torch

from conftest import CONFIGS, checkpoint_for, full_logits, random_prompts, strong_engine
from simpleloop.loop.depth_head import (DepthHead, DepthHeadConfig, checkpoint_head_config, decide, pool_features,
                                         read_head_file, save_head_file)

ATOL = 2e-4
PAGES = pytest.mark.parametrize("page_size", [1, 4])
DEVICE = os.environ.get("SIMPLELOOP_TEST_DEVICE", "cpu")  # (the device conftest's engines use)
DEEPEST = {"ouro": 3, "dory": 4}  # the tiny configs' trained ranges: 1-3 and 1-4


def head_file(tmp_path, max_loops: int, hidden: int = 64, k_min: int = 1, tau: float = 0.5, seed: int = 1,
              bias: list[float] | None = None, scale: float = 0.1, name: str = "depth_head.safetensors") -> str:
    """A random head (``bias`` with zero weights: the same depth for every prompt)."""
    head = DepthHead(DepthHeadConfig(max_loops=max_loops, k_min=k_min, tau=tau), hidden)
    with torch.no_grad():
        if bias is None:
            g = torch.Generator().manual_seed(seed)
            head.weight.copy_(torch.randn(head.weight.shape, generator=g) * scale)
        else:
            head.bias.copy_(torch.tensor(bias))
    path = os.path.join(str(tmp_path), name)
    save_head_file(path, head)
    return path


def auto_engine(arch, tmp_path, head=None, **kw):
    k = DEEPEST[arch]
    return strong_engine(arch, max_loops=k, depth_head=head or head_file(tmp_path, k), **kw)


def _greedy(n=6, **kw):
    return {"max_new_tokens": n, "temperature": 0.0, "return_logprob": True, **kw}


def _depth(out) -> int:
    return out["meta_info"]["loop_schedule"]["num_loops"]


def _same(outs, refs):
    for o, r in zip(outs, refs):
        assert o["output_ids"] == r["output_ids"]
        lo, lr = o["meta_info"]["output_token_logprobs"], r["meta_info"]["output_token_logprobs"]
        assert max(abs(a - b) for a, b in zip(lo, lr)) < ATOL


def _assert_no_leak(engine):
    sch, runner = engine.scheduler, engine.runner
    assert sch._inflight is None and not sch.running and not sch.auto_waiting and sch.chunked_req is None
    assert runner.req_to_token_pool.available_size() == runner.req_to_token_pool.size
    cached = sch.tree_cache.total_size() if hasattr(sch.tree_cache, "total_size") else 0
    assert runner.token_allocator.available_size() + cached == runner.max_total_tokens
    for g in range(1, len(runner.allocators)):
        assert runner.allocators[g].available_size() + sch.tree_cache.window_size(g) == runner.family_capacity[g], g


# ------------------------------------------------------------------- the head
def test_decision_rule_and_pooling():
    cfg = DepthHeadConfig(max_loops=4, k_min=2, tau=0.5)
    assert cfg.num_outputs == 2  # c_2, c_3
    assert decide([0.9, 0.9], cfg) == 4 and decide([0.4, 0.9], cfg) == 2 and decide([0.9, 0.1], cfg) == 3
    assert decide([0.6, 0.9], cfg, tau=0.7) == 2 and decide([0.9, 0.9], cfg, cap=3) == 3
    with pytest.raises(ValueError):
        DepthHeadConfig(max_loops=3, k_min=4)
    with pytest.raises(ValueError):
        DepthHeadConfig(max_loops=3, input="prelude")
    z = torch.arange(12, dtype=torch.float32).view(6, 2)
    f = pool_features(z, [2, 4])
    assert torch.equal(f, torch.tensor([[1.0, 2.0, 2.0, 3.0], [7.0, 8.0, 10.0, 11.0]]))


def test_head_file_round_trip(tmp_path):
    path = head_file(tmp_path, 3, k_min=1, tau=0.3)
    cfg, tensors = read_head_file(path)
    assert cfg == DepthHeadConfig(max_loops=3, k_min=1, tau=0.3)
    assert tensors["depth_head.weight"].shape == (2, 128) and tensors["depth_head.bias"].shape == (2,)


# ---------------------------------------------------- equal to the fixed depth
@PAGES
@pytest.mark.parametrize("arch", ["ouro", "dory"])
def test_auto_equals_the_fixed_depth_it_chose(arch, page_size, tmp_path):
    engine = auto_engine(arch, tmp_path, page_size=page_size)
    prompts = random_prompts(10, 4, 20, seed=5)
    outs = engine.generate(input_ids=prompts, sampling_params=_greedy(6, num_loops="auto"))
    depths = [_depth(o) for o in outs]
    assert len(set(depths)) >= 2  # the head spreads these prompts over depths
    for o in outs:
        sched = o["meta_info"]["loop_schedule"]
        assert sched["kv_policy"] == engine.runner.runtime.kv_policy
        assert len(sched["auto"]["scores"]) == DEEPEST[arch] - 1
    ref = strong_engine(arch, max_loops=DEEPEST[arch], page_size=page_size)
    fixed = ref.generate(input_ids=prompts, sampling_params=[_greedy(6, num_loops=d) for d in depths])
    _same(outs, fixed)
    assert all("auto" not in f["meta_info"]["loop_schedule"] for f in fixed)
    # the same prompts again: the decisions are reused, the prompts hit the prefix cache at their depths
    again = engine.generate(input_ids=prompts, sampling_params=_greedy(6, num_loops="auto"))
    _same(again, fixed)
    assert [_depth(o) for o in again] == depths and engine.scheduler.num_auto_reused == len(prompts)
    assert all(o["meta_info"]["cached_tokens"] >= len(p) - page_size for o, p in zip(again, prompts))
    if arch == "ouro":  # (per_loop: the uncached recompute at the decided depth is the oracle)
        for p, o, d in zip(prompts[:4], outs, depths):
            logits = full_logits(ref, p + o["output_ids"], d)
            assert [int(logits[len(p) - 1 + t].argmax()) for t in range(6)] == o["output_ids"]
    _assert_no_leak(engine)


def test_auto_writes_no_kv_past_its_depth(tmp_path):
    engine = auto_engine("ouro", tmp_path)
    pool, layout = engine.runner.kv_pool, engine.runner.cache_layout
    for b in (*pool.k_buffers, *pool.v_buffers):
        b[1:] = float("nan")  # (row 0 is the dummy row)
    prompts = random_prompts(8, 5, 16, seed=6)
    outs = engine.generate(input_ids=prompts, sampling_params=_greedy(4, num_loops="auto"))
    assert len({_depth(o) for o in outs}) >= 2
    tree = engine.scheduler.tree_cache
    for p, o in zip(prompts, outs):
        d = _depth(o)
        rows, _ = tree.match_prefix((engine.runner.runtime.kv_policy, d), p)
        assert len(rows) == len(p)
        for layer, loop, slot in layout.visits():
            written = torch.isfinite(pool.k_buffers[slot][rows]).all() and torch.isfinite(pool.v_buffers[slot][rows]).all()
            untouched = torch.isnan(pool.k_buffers[slot][rows]).all() and torch.isnan(pool.v_buffers[slot][rows]).all()
            assert (written if loop < d else untouched), (layer, loop, d)


@PAGES
def test_the_decision_reads_the_first_chunk(page_size, tmp_path):
    head = head_file(tmp_path, 3)
    engine = auto_engine("ouro", tmp_path, head=head, chunked_prefill_size=8, page_size=page_size)
    prompts = random_prompts(5, 20, 30, seed=9)
    outs = engine.generate(input_ids=prompts, sampling_params=_greedy(5, num_loops="auto"))
    # the head saw the first 8 tokens: the same scores as a prompt of those 8 tokens alone
    alone = auto_engine("ouro", tmp_path, head=head)
    first = alone.generate(input_ids=[p[:8] for p in prompts], sampling_params=_greedy(1, num_loops="auto"))
    for o, f in zip(outs, first):
        a, b = o["meta_info"]["loop_schedule"]["auto"]["scores"], f["meta_info"]["loop_schedule"]["auto"]["scores"]
        assert max(abs(x - y) for x, y in zip(a, b)) < 1e-4 and _depth(o) == _depth(f)
    ref = strong_engine("ouro", max_loops=3, chunked_prefill_size=8, page_size=page_size)
    _same(outs, ref.generate(input_ids=prompts, sampling_params=[_greedy(5, num_loops=_depth(o)) for o in outs]))
    _assert_no_leak(engine)


@PAGES
def test_a_cached_prefix_is_probed_then_reused_at_the_chosen_depth(page_size, tmp_path):
    head = head_file(tmp_path, 3, bias=[3.0, -3.0])  # every prompt: depth 2
    engine = auto_engine("ouro", tmp_path, head=head, page_size=page_size)
    system = random_prompts(1, 80, 80, seed=7)[0]  # (a probe needs AUTO_PROBE_MIN_TOKENS cached)
    qs = random_prompts(4, 3, 6, seed=8)
    first = engine.generate(input_ids=system + qs[0], sampling_params=_greedy(4, num_loops="auto"))
    assert _depth(first) == 2 and engine.scheduler.num_auto_probes == 0
    rest = [engine.generate(input_ids=system + q, sampling_params=_greedy(4, num_loops="auto")) for q in qs[1:]]
    assert engine.scheduler.num_auto_probes == 3
    assert all(_depth(o) == 2 and o["meta_info"]["cached_tokens"] >= 80 - page_size for o in rest)
    ref = strong_engine("ouro", max_loops=3, page_size=page_size)
    _same([first, *rest], ref.generate(input_ids=[system + q for q in qs], sampling_params=_greedy(4, num_loops=2)))
    _assert_no_leak(engine)
    # prompts that share the cached prefix, arriving together: probed in one forward (a probe keeps no KV, so
    # they need not wait for one another as prompts prefilled together do)
    more = random_prompts(5, 3, 6, seed=9)
    f0, p0 = engine.scheduler.num_auto_forwards, engine.scheduler.num_auto_probes
    outs = engine.generate(input_ids=[system + q for q in more], sampling_params=_greedy(4, num_loops="auto"))
    assert engine.scheduler.num_auto_probes - p0 == 5 and engine.scheduler.num_auto_forwards - f0 == 1
    _same(outs, ref.generate(input_ids=[system + q for q in more], sampling_params=_greedy(4, num_loops=2)))
    _assert_no_leak(engine)


def test_n_samples_decide_once(tmp_path):
    engine = auto_engine("ouro", tmp_path)
    prompt = random_prompts(1, 40, 40, seed=21)[0]
    outs = engine.generate(input_ids=prompt, sampling_params={**_greedy(6, num_loops="auto"), "n": 4})
    assert len({tuple(o["output_ids"]) for o in outs}) == 1 and len({_depth(o) for o in outs}) == 1
    sch = engine.scheduler
    assert sch.num_auto_forwards == 1 and sch.num_auto_reused == 3
    assert sorted(o["meta_info"]["cached_tokens"] for o in outs)[1] >= 39
    _assert_no_leak(engine)


@pytest.mark.parametrize("radix", [True, False])
def test_copies_admitted_in_one_forward_are_each_scored(tmp_path, radix):
    """What "decided once" covers (docs/user_guide/loop_depth.md, *Repeated prompts*): copies of a prompt that wait for
    the first one's prefill take its remembered decision without a forward. Copies admitted in the same forward, a
    prompt shorter than the in-batch sharing threshold or any prompt without the radix cache, are each scored there:
    the head reads one row per copy, of the same tokens, and gives them the same scores and depth."""
    engine = auto_engine("ouro", tmp_path, disable_radix_cache=not radix)
    head, scored = engine.runner.depth_head, []
    score = head.scores
    head.scores = lambda z, lens: scored.append(len(lens)) or score(z, lens)
    outs = engine.generate(input_ids=[7], sampling_params={**_greedy(4, num_loops="auto"), "n": 3})
    assert scored == [3] and engine.scheduler.num_auto_reused == 0
    assert len({tuple(o["meta_info"]["loop_schedule"]["auto"]["scores"]) for o in outs}) == 1
    assert len({_depth(o) for o in outs}) == 1
    scored.clear()
    long = random_prompts(1, 40, 40, seed=21)[0]
    engine.generate(input_ids=long, sampling_params={**_greedy(4, num_loops="auto"), "n": 3})
    assert scored == ([1] if radix else [3])
    _assert_no_leak(engine)


@pytest.mark.parametrize("overlap", [False, True])
def test_an_auto_request_whose_budget_the_pool_cannot_hold_runs_alone(tmp_path, overlap):
    """A KV pool smaller than the context and a budget larger than the pool: prompt + the tokens the request is owed
    never fit, so the automatic-depth admission never took it ("cannot schedule pending requests"), as the fixed-depth
    one did not (test_engine.py). Alone in the engine it is admitted without its future tokens, and ends as "length"
    with the tokens of a fixed-depth request at the depth its head chose."""
    kw = dict(max_total_tokens=16, max_context_len=64, chunked_prefill_size=8, page_size=1,
              schedule_conservativeness=1.0, disable_overlap_schedule=not overlap)
    sp = {"max_new_tokens": 40, "ignore_eos": True, "temperature": 0.0}
    engine = auto_engine("ouro", tmp_path, **kw)
    out = engine.generate(input_ids=[1, 2, 3], sampling_params={**sp, "num_loops": "auto"})
    assert out["meta_info"]["finish_reason"] == "length" and 3 <= len(out["output_ids"]) < 40
    ref = strong_engine("ouro", max_loops=3, **kw).generate(input_ids=[1, 2, 3],
                                                             sampling_params={**sp, "num_loops": _depth(out)})
    assert out["output_ids"] == ref["output_ids"]
    assert engine.scheduler.num_kv_truncations == 1
    _assert_no_leak(engine)


@PAGES
def test_auto_and_fixed_requests_share_batches(page_size, tmp_path):
    engine = auto_engine("ouro", tmp_path, page_size=page_size)
    prompts = random_prompts(9, 4, 14, seed=11)
    asks = ["auto", 1, "auto", 3, 2, "auto", 3, "auto", 1]
    outs = engine.generate(input_ids=prompts, sampling_params=[_greedy(8, num_loops=k) for k in asks])
    depths = [_depth(o) for o in outs]
    assert all(d == k for d, k in zip(depths, asks) if k != "auto")
    ref = strong_engine("ouro", max_loops=3, page_size=page_size)
    _same(outs, ref.generate(input_ids=prompts, sampling_params=[_greedy(8, num_loops=d) for d in depths]))
    _assert_no_leak(engine)


@pytest.mark.parametrize("overlap", [True, False])
def test_retraction_keeps_the_decision(overlap, tmp_path):
    head = head_file(tmp_path, 3)
    prompts = random_prompts(8, 6, 12, seed=4)
    big = auto_engine("ouro", tmp_path, head=head, max_total_tokens=4096)
    ref = big.generate(input_ids=prompts, sampling_params=_greedy(16, num_loops="auto"))
    small = auto_engine("ouro", tmp_path, head=head, max_total_tokens=160, chunked_prefill_size=16,
                        schedule_conservativeness=0.0, disable_overlap_schedule=not overlap)
    out = small.generate(input_ids=prompts, sampling_params=_greedy(16, num_loops="auto"))
    assert small.scheduler.num_retractions > 0
    assert [_depth(o) for o in out] == [_depth(o) for o in ref]
    assert [o["output_ids"] for o in out] == [o["output_ids"] for o in ref]
    _assert_no_leak(small)


def test_abort_of_a_request_whose_depth_is_pending(tmp_path):
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req, request_depth

    engine = auto_engine("ouro", tmp_path)
    sch = engine.scheduler
    depth, auto = request_depth(engine.runner, "auto")
    assert (depth, auto) == (3, True)
    req = Req(rid="a", origin_input_ids=[1, 2, 3, 4], sampling_params=SamplingParams(max_new_tokens=4), num_loops=depth,
              kv_policy=engine.runner.runtime.kv_policy, auto_depth=True)
    sch.add_request(req)
    assert list(sch.auto_waiting) == [req] and not sch.waiting and sch.has_work()
    sch.abort([req])
    assert req.finished_reason == "abort" and not sch.auto_waiting and not sch.has_work()


# ------------------------------------------------------------------ configuration
def test_engine_default_auto_and_errors(tmp_path):
    from simpleloop import ServerArgs

    head = head_file(tmp_path, 3)
    engine = strong_engine("ouro", depth_head=head, num_loops="auto")  # max_loops follows the head
    assert engine.runner.max_loops == 3 and engine.runner.default_auto
    prompts = random_prompts(3, 4, 10, seed=2)
    outs = engine.generate(input_ids=prompts, sampling_params=_greedy(3))
    assert all("auto" in o["meta_info"]["loop_schedule"] for o in outs)
    fixed = engine.generate(input_ids=prompts[0], sampling_params=_greedy(3, num_loops=2))
    assert fixed["meta_info"]["loop_schedule"] == {"num_loops": 2, "kv_policy": engine.runner.runtime.kv_policy}
    # a threshold of 1 stops every request at k_min, of 0 runs every one at K
    shallow = strong_engine("ouro", depth_head=head, num_loops="auto", depth_head_tau=1.0)
    assert {_depth(o) for o in shallow.generate(input_ids=prompts, sampling_params=_greedy(2))} == {1}
    deep = strong_engine("ouro", depth_head=head, num_loops="auto", depth_head_tau=0.0)
    assert {_depth(o) for o in deep.generate(input_ids=prompts, sampling_params=_greedy(2))} == {3}
    # a head capped by max_loops chooses at most max_loops
    capped = strong_engine("ouro", depth_head=head, num_loops=2, max_loops=2, depth_head_tau=0.0)
    assert {_depth(o) for o in capped.generate(input_ids=prompts, sampling_params=_greedy(2, num_loops="auto"))} == {2}
    assert ServerArgs(model_path="x", num_loops="3").num_loops == 3
    with pytest.raises(ValueError):
        ServerArgs(model_path="x", num_loops="deep")
    plain = strong_engine("ouro", max_loops=3)
    with pytest.raises(ValueError, match="depth head"):
        plain.generate(input_ids=[1, 2, 3], sampling_params=_greedy(2, num_loops="auto"))
    with pytest.raises(ValueError, match="depth head"):
        strong_engine("ouro", num_loops="auto")
    with pytest.raises(ValueError):  # deeper than the checkpoint was trained
        strong_engine("ouro", depth_head=head_file(tmp_path, 5, name="deep.safetensors"))


def test_a_head_whose_floor_is_above_max_loops_is_refused_at_start_up(tmp_path):
    """A head's k_min above the engine's max_loops: no depth it may choose fits, so the engine refuses to start
    (it used to start, then stop its loop at the first automatic request)."""
    head = head_file(tmp_path, 3, k_min=2)
    with pytest.raises(ValueError, match="k_min=2"):
        strong_engine("ouro", depth_head=head, num_loops=1, max_loops=1)
    engine = strong_engine("ouro", depth_head=head, num_loops=1, max_loops=2)  # (fixed requests still ask for 1)
    outs = engine.generate(input_ids=random_prompts(2, 4, 8, seed=1),
                           sampling_params=[_greedy(2, num_loops="auto"), _greedy(2)])
    assert [_depth(o) for o in outs] == [2, 1]
    _assert_no_leak(engine)


def test_a_head_the_model_cannot_run_is_refused_at_start_up(tmp_path, monkeypatch):
    """Checked when the engine starts, not by the first automatic request: the head's width against the model's,
    its tensors, the model's loop-block output (Inkling 2 has none), a dummy load of a checkpoint's head."""
    from safetensors.torch import save_file

    from simpleloop.models.base import LoopCausalLM
    from simpleloop.models.ouro import OuroForCausalLM

    with pytest.raises(ValueError, match="another model"):  # trained for a hidden size of 48, the model's is 64
        strong_engine("ouro", depth_head=head_file(tmp_path, 3, hidden=48, name="h48.safetensors"), max_loops=3)
    good = head_file(tmp_path, 3)
    cfg, tensors = read_head_file(good)
    no_weight = str(tmp_path / "no_weight.safetensors")
    save_file({"depth_head.bias": tensors["depth_head.bias"]}, no_weight,
              metadata={"depth_head": json.dumps(cfg.to_dict())})
    with pytest.raises(ValueError, match="depth_head.weight"):
        strong_engine("ouro", depth_head=no_weight, max_loops=3)
    with monkeypatch.context() as m:
        m.setattr(OuroForCausalLM, "loop_output", LoopCausalLM.loop_output)
        with pytest.raises(ValueError, match="loop block's output"):
            strong_engine("ouro", depth_head=good, max_loops=3)
    # a checkpoint that declares a head, loaded with dummy weights: it holds no tensors
    ouro = CONFIGS["ouro"]()
    d = {k: v for k, v in cfg.to_dict().items() if k != "max_loops"}
    with pytest.raises(ValueError, match="dummy"):
        strong_engine("ouro", cfg={**ouro, "loop_config": {"depth_head": d}}, max_loops=3)
    # Inkling 2: refused before its weights are read
    pytest.importorskip("transformers.models.inkling2_loop")
    from transformers.models.inkling2_loop import Inkling2LoopTextConfig

    from simpleloop import Engine
    from test_inkling import TINY

    ckpt = tmp_path / "inkling"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({**Inkling2LoopTextConfig(**TINY).to_dict(),
                                                  "architectures": ["Inkling2LoopForCausalLM"]}))
    with pytest.raises(ValueError, match="loop block's output"):
        Engine(model_path=str(ckpt), device=DEVICE, dtype="float32", skip_tokenizer_init=True, max_total_tokens=4096,
               depth_head=good)


def test_decoding_requests_step_after_an_auto_forward(tmp_path):
    """An automatic-depth forward is a prefill: the requests decoding meanwhile get the next step, before the
    prompts it probed (waiting at their depths now) are prefilled, as after any prefill slot."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    head = head_file(tmp_path, 3, bias=[3.0, -3.0])  # every prompt: depth 2
    engine = auto_engine("ouro", tmp_path, head=head, disable_overlap_schedule=True)
    sch, policy = engine.scheduler, engine.runner.runtime.kv_policy
    system = random_prompts(1, 80, 80, seed=7)[0]
    engine.generate(input_ids=system + [5, 6, 7], sampling_params=_greedy(2, num_loops="auto"))  # cached at depth 2

    def req(rid, ids, depth, auto=False):
        sp = SamplingParams(max_new_tokens=24, temperature=0.0, ignore_eos=True)
        return Req(rid=rid, origin_input_ids=ids, sampling_params=sp, num_loops=depth, kv_policy=policy, auto_depth=auto)

    decoding = [req(f"d{i}", p, 1) for i, p in enumerate(random_prompts(2, 4, 8, seed=3))]
    for r in decoding:
        sch.add_request(r)
    while sch.waiting or sch.chunked_req is not None:
        sch.step()
    assert all(r.output_ids and not r.finished for r in decoding)
    probed = [req(f"a{i}", system + q, 3, auto=True) for i, q in enumerate(random_prompts(2, 3, 6, seed=8))]
    for r in probed:
        sch.add_request(r)
    p0 = sch.num_auto_probes
    while sch.num_auto_probes == p0:  # (after the decoding requests' prefill, they are owed a step first)
        sch.step()
    # the automatic-depth forward: both probed, both waiting at depth 2
    assert sch.num_auto_probes - p0 == 2 and all(r in sch.waiting and r.num_loops == 2 for r in probed)
    lens = [len(r.output_ids) for r in decoding]
    sch.step()  # a decode step, not a prefill of the probed prompts
    assert [len(r.output_ids) for r in decoding] == [n + 1 for n in lens]
    assert all(r in sch.waiting for r in probed)
    while sch.has_work():
        sch.step()
    assert all(r.finished for r in [*decoding, *probed])
    _assert_no_leak(engine)


def test_the_decision_cache_keys_on_the_tokens(tmp_path):
    """Two windows whose Python hashes are equal (an int hashes modulo 2**61 - 1) do not share a decision."""
    from types import SimpleNamespace

    key = auto_engine("ouro", tmp_path).scheduler._decision_key
    a, b = [5, 7, 9], [5 + 2**61 - 1, 7, 9]
    assert hash(tuple(a)) == hash(tuple(b))
    ra, rb = SimpleNamespace(origin_input_ids=a), SimpleNamespace(origin_input_ids=b)
    assert key(ra, 3) != key(rb, 3)
    assert key(ra, 3) == key(SimpleNamespace(origin_input_ids=list(a)), 3) and key(ra, 2) != key(ra, 3)


def test_a_checkpoint_carries_its_head(tmp_path):
    """``depth_head.*`` tensors beside the model's and ``loop_config.depth_head`` in config.json: the engine
    loads the model strictly without them and the head from them; the trainer's model loader skips them."""
    from safetensors.torch import save_file

    from simpleloop import Engine, ServerArgs
    from simpleloop.train.model_io import build_model
    from simpleloop.utils.hf_config import HFConfig

    cfg = CONFIGS["ouro"]()
    head_path = head_file(tmp_path, 3, tau=0.4)
    hcfg, htensors = read_head_file(head_path)
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    tensors = {k: v.contiguous() for k, v in checkpoint_for("ouro", cfg).items()}
    save_file({**tensors, **htensors}, str(ckpt / "model.safetensors"))
    d = {k: v for k, v in hcfg.to_dict().items() if k != "max_loops"}
    (ckpt / "config.json").write_text(json.dumps({**cfg, "loop_config": {"depth_head": d}}))
    assert checkpoint_head_config(HFConfig(json.loads((ckpt / "config.json").read_text())), 3) == hcfg
    args = dict(model_path=str(ckpt), skip_tokenizer_init=True, device=DEVICE, dtype="float32", max_total_tokens=4096,
                max_running_requests=16, max_loops=3, prefill_interleave_waiting=4, prefill_drain_tokens=4096,
                prefill_mixed_burst=0, prefill_mixed_tokens=0)
    engine = Engine(ServerArgs(**args))
    assert engine.runner.depth_head is not None and engine.runner.depth_head.cfg.tau == 0.4
    by_file = strong_engine("ouro", max_loops=3, depth_head=head_path)
    prompts = random_prompts(6, 4, 14, seed=12)
    a = engine.generate(input_ids=prompts, sampling_params=_greedy(4, num_loops="auto"))
    b = by_file.generate(input_ids=prompts, sampling_params=_greedy(4, num_loops="auto"))
    assert [_depth(o) for o in a] == [_depth(o) for o in b]
    _same(a, b)
    model, _, _ = build_model(str(ckpt))  # (strict: would raise on depth_head.*)
    assert not any(n.startswith("depth_head") for n, _ in model.named_parameters())


# --------------------------------------------------------------------------- HTTP
def test_auto_over_http(tmp_path):
    from test_http_server import GREEDY, call, serve_tiny

    async def with_head(app, engine, tok):
        body = {"prompt": "the loop ends where it began", **GREEDY}
        status, o, _ = await call(app, "POST", "/v1/completions", {**body, "num_loops": "auto"})
        assert status == 200
        sched = o["loop_schedule"]
        assert 1 <= sched["num_loops"] <= 3 and len(sched["auto"]["scores"]) == 2
        _, f, _ = await call(app, "POST", "/v1/completions", {**body, "num_loops": sched["num_loops"]})
        assert f["choices"][0]["text"] == o["choices"][0]["text"]
        _, g, _ = await call(app, "POST", "/generate", {"text": body["prompt"], "sampling_params": {
            "temperature": 0, "max_new_tokens": 24, "ignore_eos": True, "num_loops": "auto"}})
        assert g["meta_info"]["loop_schedule"]["num_loops"] == sched["num_loops"]
        status, o, _ = await call(app, "POST", "/v1/completions", {**body, "num_loops": "deep"})
        assert status == 400 and o["error"]["param"] == "num_loops"
        _, info, _ = await call(app, "GET", "/get_model_info")
        assert info["loops"]["depth_head"]["max_loops"] == 3

    async def without(app, engine, tok):
        status, o, _ = await call(app, "POST", "/v1/completions", {"prompt": "abc", "max_tokens": 2, "num_loops": "auto"})
        assert status == 400 and o["error"]["param"] == "num_loops" and "depth head" in o["error"]["message"]

    serve_tiny(with_head, depth_head=head_file(tmp_path, 3))
    serve_tiny(without)


# ------------------------------------------------------------------- the trainer
def test_depth_labels_and_auc():
    from simpleloop.train.depth_head import auc, depth_labels

    L = torch.tensor([[3.0, 2.0, 1.9, 1.95],   # 1 -> deeper helps; 2 -> 3 helps by 0.1; 3 -> 4 does not
                      [2.0, 2.0, 2.0, 2.0],    # nothing helps
                      [2.0, 2.1, 2.2, 1.0]])   # non-monotone: depth 4 helps every earlier depth
    assert depth_labels(L, 1, 0.05).tolist() == [[1, 1, 0], [0, 0, 0], [1, 1, 1]]
    assert depth_labels(L, 2, 0.15).tolist() == [[0, 0], [0, 0], [1, 1]]
    assert auc(torch.tensor([0.1, 0.4, 0.35, 0.8]), torch.tensor([0, 0, 1, 1.0])) == 0.75
    assert auc(torch.tensor([0.5, 0.5]), torch.tensor([0, 1.0])) == 0.5


def _tiny_checkpoint(tmp_path, arch="ouro") -> str:
    from safetensors.torch import save_file

    cfg = CONFIGS[arch]()
    ckpt = tmp_path / f"tiny-{arch}"
    ckpt.mkdir()
    save_file({k: v.contiguous() for k, v in checkpoint_for(arch, cfg).items()}, str(ckpt / "model.safetensors"))
    (ckpt / "config.json").write_text(json.dumps(cfg))
    return str(ckpt)


@pytest.mark.parametrize("arch", ["ouro", "dory"])
def test_head_trained_on_a_table_scores_as_the_engine_does(arch, tmp_path):
    """The table's features are what the engine pools at serving (pass 1 over the prompt's decision window):
    the fitted head's scores on the table equal the engine's scores of the same prompts; the exported
    checkpoint serves the head."""
    from simpleloop import Engine, ServerArgs
    from simpleloop.train.depth_head import build_table, export_checkpoint, fit_head, head_scores

    ckpt = _tiny_checkpoint(tmp_path, arch)
    K = DEEPEST[arch]
    prompts = random_prompts(48, 4, 24, seed=31)
    conts = random_prompts(48, 4, 12, seed=32)
    examples = [{"prompt": p, "continuation": c, "source": "a" if i % 2 else "b"} for i, (p, c) in
                enumerate(zip(prompts, conts))]
    table = build_table(ckpt, examples, window=16, tokens_per_batch=200, device=DEVICE, dtype=torch.float32,
                        attention="sdpa", max_loops=K)
    assert table["losses"].shape == (48, K) and table["features"].shape[0] == 48
    assert (table["losses"] > 0).all() and table["counts"].tolist() == [len(c) for c in conts]
    assert table["readouts"]["delta"].shape == (48, K - 1) and (table["readouts"]["margin"] >= 0).all()
    # the loss of one example at depth d: the engine's log-probabilities of its continuation
    ref = strong_engine(arch, max_loops=K)
    logp = torch.log_softmax(full_logits(ref, prompts[0] + conts[0], 2), -1)
    ce = -sum(float(logp[len(prompts[0]) - 1 + j, t]) for j, t in enumerate(conts[0])) / len(conts[0])
    assert abs(ce - float(table["losses"][0, 1])) < 1e-3
    head, report = fit_head(table, k_min=1, delta=0.0, val_frac=0.25)
    assert len(report["outputs"]) == K - 1
    path = str(tmp_path / "depth_head.safetensors")
    save_head_file(path, head, extra=report)
    engine = Engine(ServerArgs(model_path=ckpt, skip_tokenizer_init=True, device=DEVICE, dtype="float32",
                               max_total_tokens=4096, max_running_requests=16, max_loops=K, depth_head=path,
                               chunked_prefill_size=16, prefill_interleave_waiting=4, prefill_drain_tokens=4096,
                               prefill_mixed_burst=0, prefill_mixed_tokens=0))
    outs = engine.generate(input_ids=prompts, sampling_params=_greedy(1, num_loops="auto"))
    want = head_scores(head, table["features"])
    for o, w in zip(outs, want):
        got = torch.tensor(o["meta_info"]["loop_schedule"]["auto"]["scores"])
        assert (got - w).abs().max() < 1e-4
    out = export_checkpoint(ckpt, path, str(tmp_path / "with-head"))
    served = Engine(ServerArgs(model_path=out, skip_tokenizer_init=True, device=DEVICE, dtype="float32",
                               max_total_tokens=4096, max_running_requests=16, max_loops=K, num_loops="auto",
                               chunked_prefill_size=16, prefill_interleave_waiting=4, prefill_drain_tokens=4096,
                               prefill_mixed_burst=0, prefill_mixed_tokens=0))
    again = served.generate(input_ids=prompts[:8], sampling_params=_greedy(1))
    assert [_depth(o) for o in again] == [_depth(o) for o in outs[:8]]


def test_a_head_over_two_depths():
    """fit --k-min 2 --max-loops 3: one output (continue from 2 to 3), labels from depths 2 and 3 only; its
    decisions are 2 or 3 whatever the table's deeper losses say."""
    from simpleloop.train.depth_head import fit_head, head_scores

    g = torch.Generator().manual_seed(5)
    n = 200
    feats = torch.randn(n, 8, generator=g)
    gain = feats[:, 0]  # depth 3 helps the requests with a large feature 0; depth 4 helps everyone (ignored)
    losses = torch.stack([torch.full((n,), 3.0), torch.full((n,), 2.0), 2.0 - 0.2 * (gain > 0).float(),
                          torch.full((n,), 0.5)], 1).double()
    table = {"features": feats, "losses": losses, "max_loops": 4}
    head, report = fit_head(table, k_min=2, max_loops=3, delta=0.1)
    assert head.cfg.max_loops == 3 and head.cfg.k_min == 2 and head.weight.shape == (1, 8)
    assert report["outputs"][0]["val_auc"] > 0.95
    depths = [decide(s, head.cfg) for s in head_scores(head, feats)]
    assert set(depths) == {2, 3}
    assert sum((d == 3) != bool(x > 0) for d, x in zip(depths, gain)) < 10
    with pytest.raises(ValueError):
        fit_head(table, k_min=3, max_loops=3)
