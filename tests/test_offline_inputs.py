"""What the offline ``Engine.generate`` accepts (CPU, tiny models): every request of a call is checked before any is
queued, and a call that raises leaves the engine as it was; a prompt holds at least one token; depths and budgets
are whole numbers >= 1, and only None means "unset"."""

import types

import pytest

from conftest import make_engine, ouro_config, strong_engine
from simpleloop import SamplingParams
from simpleloop.loop.spec import LoopSpec

G = {"max_new_tokens": 3, "temperature": 0.0}


def _clean(engine):
    """Nothing queued, running or held: every request row free, every KV token free or in the prefix cache."""
    sch, runner = engine.scheduler, engine.runner
    assert not sch.has_work() and not sch.waiting and not sch.auto_waiting and not sch.running
    assert sch.chunked_req is None
    assert runner.req_to_token_pool.available_size() == runner.req_to_token_pool.size
    assert runner.token_allocator.available_size() + sch.tree_cache.total_size() == runner.max_total_tokens


def _ids(outs):
    return [o["output_ids"] for o in outs]


def test_a_params_list_needs_one_entry_per_prompt():
    """Two prompts and a list of one sampling-params entry ran the first prompt only (``zip``); a longer list dropped
    its extra entries. Both are refused now, before anything is queued; one dict still applies to every prompt."""
    engine = strong_engine("ouro")
    prompts = [[5, 6, 7], [9, 10, 11]]
    for params in ([G], [G, G, G], []):
        with pytest.raises(ValueError, match="entries for 2 prompts"):
            engine.generate(input_ids=prompts, sampling_params=params)
        _clean(engine)
    with pytest.raises(ValueError, match="entries for 1 prompts"):
        engine.generate(input_ids=[5, 6, 7], sampling_params=[G, G])
    ref = _ids(strong_engine("ouro").generate(input_ids=prompts, sampling_params=G))
    assert _ids(engine.generate(input_ids=prompts, sampling_params=[G, G])) == ref
    assert _ids(engine.generate(input_ids=prompts, sampling_params=G)) == ref
    assert engine.generate(input_ids=[5, 6, 7], sampling_params=[G])["output_ids"] == ref[0]


def test_a_call_with_one_invalid_request_queues_none():
    """A depth past max_loops (or "auto" without a depth head) in the second request raised after the first was
    queued: the next call ran it, took its admission and its random draws. Now nothing is queued, and a sampled call
    afterwards draws what it draws on a fresh engine."""
    sampled = {"max_new_tokens": 6, "temperature": 1.0}
    engine = strong_engine("ouro")
    for bad in ({**G, "num_loops": 99}, {**G, "num_loops": "auto"}):
        with pytest.raises(ValueError, match="num_loops"):
            engine.generate(input_ids=[[5, 6, 7], [9, 10, 11]], sampling_params=[sampled, bad])
        _clean(engine)
    prompts = [[1, 2, 3], [4, 5]]
    assert _ids(engine.generate(input_ids=prompts, sampling_params=sampled)) == _ids(
        strong_engine("ouro").generate(input_ids=prompts, sampling_params=sampled))


def test_a_call_that_fails_while_running_leaves_nothing_behind():
    """A prompt larger than the KV pool is admitted at its first chunk and can never finish its prefill: the step
    raises. The call's requests leave the scheduler with it (the prompt being chunked gives its rows back), so the
    engine serves the next call as a fresh one would."""
    def small_pool():
        return make_engine(ouro_config(), max_total_tokens=16, max_context_len=64, chunked_prefill_size=8, page_size=1,
                           disable_overlap_schedule=True)

    engine = small_pool()
    with pytest.raises(RuntimeError, match="cannot schedule"):
        engine.generate(input_ids=[[1, 2, 3], list(range(1, 21))], sampling_params=G)
    _clean(engine)
    prompts = [[7, 8, 9], [4, 5]]
    assert _ids(engine.generate(input_ids=prompts, sampling_params=G)) == _ids(
        small_pool().generate(input_ids=prompts, sampling_params=G))
    _clean(engine)


def test_an_empty_prompt_is_refused_before_it_reaches_the_model():
    """An empty prompt passed every check: its prefill row of no tokens read the previous request's last hidden state
    (or row -1), so its output was another prompt's. Refused now, first in a batch, in the middle, alone, and for a
    text prompt that tokenizes to nothing; nothing is allocated and no forward runs."""
    engine = strong_engine("ouro")
    calls = []
    forward = engine.runner.forward
    engine.runner.forward = lambda *a, **k: calls.append(1) or forward(*a, **k)
    for bad in ([[]], [[], [7, 8]], [[7, 8], []], [[1], [], [2]]):
        with pytest.raises(ValueError, match="empty"):
            engine.generate(input_ids=bad, sampling_params=G)
        _clean(engine)
    engine.tokenizer = types.SimpleNamespace(encode=lambda s: [ord(c) % 50 + 1 for c in s], decode=lambda ids: "",
                                             eos_token_id=None)
    with pytest.raises(ValueError, match="empty"):
        engine.generate(["ab", ""], sampling_params=G)
    with pytest.raises(ValueError, match="pass prompt or input_ids"):
        engine.generate(sampling_params=G)
    assert not calls
    _clean(engine)
    assert engine.generate(input_ids=[[]] * 0, sampling_params=G) == []  # (no prompts: nothing to run)
    assert len(engine.generate(input_ids=[[7, 8]], sampling_params=G)[0]["output_ids"]) == 3


@pytest.mark.parametrize("name", ["max_new_tokens", "n", "num_loops"])
def test_counts_are_whole_numbers_of_at_least_one(name):
    """``num_loops=0`` ran at the default depth (``or``), ``max_new_tokens=0`` still produced a token, and a float
    depth passed the range check, then failed inside the forward. A count is an integer >= 1 now (an integral float
    is taken as that integer, as ``top_k`` is); only None leaves ``num_loops`` unset."""
    for bad in (0, -1, True, False, 1.5, float("nan"), "2"):
        with pytest.raises(ValueError, match=name):
            SamplingParams(**{name: bad})
    p = SamplingParams(**{name: 2.0})
    assert getattr(p, name) == 2 and type(getattr(p, name)) is int
    if name == "num_loops":
        assert SamplingParams(num_loops=None).num_loops is None and SamplingParams(num_loops="auto").num_loops == "auto"
    else:
        with pytest.raises(ValueError, match=name):
            SamplingParams(**{name: None})


def test_engine_depth_and_budget_values():
    """End to end: the smallest valid values run as asked; 0 is refused by the request and by the server's
    arguments, not replaced by a default."""
    engine = strong_engine("ouro")
    out = engine.generate(input_ids=[5, 6, 7], sampling_params={**G, "num_loops": 1, "max_new_tokens": 1})
    assert out["meta_info"]["loop_schedule"]["num_loops"] == 1 and len(out["output_ids"]) == 1
    for bad in ({"num_loops": 0}, {"max_new_tokens": 0}, {"n": 0}):
        with pytest.raises(ValueError):
            engine.generate(input_ids=[5, 6, 7], sampling_params={**G, **bad})
        _clean(engine)
    for kw in ({"num_loops": 0}, {"max_loops": 0}, {"num_loops": 1.5}, {"num_loops": True}, {"max_loops": 2.5}):
        with pytest.raises(ValueError, match=f"{next(iter(kw))} must be"):
            make_engine(ouro_config(), **kw)
    assert make_engine(ouro_config(), num_loops=1, max_loops=1).runner.default_loops == 1
    spec = LoopSpec(3, 1, 4)
    for bad in (0, True, 2.0, 1.5, None):
        with pytest.raises(ValueError, match="num_loops must be"):
            spec.check_loops(bad)
    import numpy as np

    assert spec.check_loops(np.int64(2)) == 2 and type(spec.check_loops(np.int64(2))) is int
