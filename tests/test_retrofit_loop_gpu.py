"""The retrofit's loop mechanics (test_retrofit_loop.py) in the engine's bf16 kernels: as converted, every option is
the dense model bit for bit at depths 1-3 (FlashInfer / trtllm-gen attention, fused norms and rope, the windowed KV
family, CUDA graphs incl. mixed depths in one decode batch); trained-looking, graph decode equals eager decode and
bf16 stays close to float32; the bf16 training forward (FA4 / SDPA varlen, read-only visits) stays inside the
engine's bf16 envelope and its backward reaches every loop tensor. Skipped without CUDA."""

from __future__ import annotations

import pytest
import torch

from conftest import full_logits, random_prompts
from simpleloop.managers.io_struct import SamplingParams

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

SHAPES = dict(hidden_size=256, head_dim=64, num_attention_heads=8, num_key_value_heads=4, intermediate_size=512)
CASES = {
    "token_gates": dict(token_gates=True),
    "share_prev": dict(kv_policy="share_prev"),
    "share_prev2": dict(kv_policy="share_prev(2)"),
    "window": dict(kv_policy="first_global_window(16)", token_gates=True),
    "restart": dict(topology="restart", message_rank=16),
    "restart_attn": dict(topology="restart", message_rank=16, message_targets=("attn", "mlp")),
}


def _backend_ok(backend):
    return backend != "trtllm" or torch.cuda.get_device_capability()[0] == 10


def _setup(tmp_path, case):
    from test_retrofit import _write, qwen3_checkpoint, qwen3_config

    from simpleloop.train.retrofit import retrofit

    cfg = qwen3_config(**SHAPES, torch_dtype="bfloat16")
    sd = {k: v.to(torch.bfloat16) for k, v in qwen3_checkpoint(cfg).items()}
    dense = _write(tmp_path / "dense", cfg, sd)
    retrofit(dense, str(tmp_path / "loop"), (2, 4), loops=2, max_loops=3, **CASES[case])
    return cfg, dense, str(tmp_path / "loop")


def _eng(path, backend="auto", dtype="bfloat16", **kw):
    from simpleloop import Engine, ServerArgs

    return Engine(ServerArgs(model_path=str(path), skip_tokenizer_init=True, device="cuda", dtype=dtype,
                             attention_backend=backend, max_total_tokens=8192, max_running_requests=8, **kw))


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("backend", ["flashinfer", "trtllm"])
def test_converted_options_equal_dense_in_bf16_kernels(tmp_path, backend, case):
    if not _backend_ok(backend):
        pytest.skip("trtllm-gen needs sm100")
    _, dense, loop = _setup(tmp_path, case)
    d, c = _eng(dense, backend), _eng(loop, backend, max_loops=3)
    if "window" in case:
        assert [f.window for f in c.runner.families] == [None, 16]
    prompts = random_prompts(4, 20, 60, seed=6)
    for ids in prompts[:2]:
        ref = full_logits(d, ids)
        for depth in (1, 2, 3):
            assert torch.equal(full_logits(c, ids, depth), ref), depth
    sp = dict(max_new_tokens=24, temperature=0.0)
    want = [o["output_ids"] for o in d.generate(input_ids=prompts, sampling_params=sp)]
    for depth in (1, 2, 3):
        got = [o["output_ids"] for o in c.generate(input_ids=prompts, sampling_params={**sp, "num_loops": depth})]
        assert got == want, depth
    mixed = [SamplingParams(max_new_tokens=24, temperature=0.0, num_loops=k) for k in (1, 2, 3, 2)]
    got = [o["output_ids"] for o in c.generate(input_ids=prompts, sampling_params=mixed)]
    assert got == want


@pytest.mark.parametrize("case", sorted(CASES))
def test_moved_options_graphs_equal_eager(tmp_path, case):
    from test_retrofit_loop import _move

    _, _, loop = _setup(tmp_path, case)
    _move(loop, seed=13)
    graphs, eager = _eng(loop, max_loops=3), _eng(loop, max_loops=3, disable_cuda_graph=True)
    prompts = random_prompts(4, 20, 60, seed=6)
    sp = dict(max_new_tokens=24, temperature=0.0)
    for depth in (2, 3):
        a = [o["output_ids"] for o in graphs.generate(input_ids=prompts, sampling_params={**sp, "num_loops": depth})]
        b = [o["output_ids"] for o in eager.generate(input_ids=prompts, sampling_params={**sp, "num_loops": depth})]
        assert a == b, depth
    mixed = [SamplingParams(max_new_tokens=24, temperature=0.0, num_loops=k) for k in (3, 1, 2, 3)]
    a = [o["output_ids"] for o in graphs.generate(input_ids=prompts, sampling_params=mixed)]
    b = [o["output_ids"] for o in eager.generate(input_ids=prompts, sampling_params=mixed)]
    assert a == b
    fp32 = _eng(loop, dtype="float32", max_loops=3)
    for ids in prompts[:2]:
        for depth in (2, 3):
            lo, hi = full_logits(graphs, ids, depth).float(), full_logits(fp32, ids, depth).float()
            assert (lo.argmax(-1) == hi.argmax(-1)).float().mean() > 0.9, depth
            assert float((lo - hi).abs().max()) < 0.1 * float(hi.abs().max()), depth


@pytest.mark.parametrize("case", sorted(CASES))
def test_training_forward_and_backward_on_cuda(tmp_path, case):
    """Trained-looking checkpoint (gates moved at scale 0.4) at depth 3 on CUDA: the float32 training forward (SDPA
    varlen) equals the float32 engine (rel 1e-4: the same function); the bf16 training forward (FA4 where available)
    stays within 2.5 x the bf16 engine's own distance to float32 (one 48-token prompt: the ratio of the two small KLs
    varied from 1.0 to 1.8 across runs and nodes; a wrong function is O(0.1-1)); its backward
    gives finite, non-zero gradients to every loop tensor."""
    from test_retrofit_loop import _move
    from test_train_gpu import _logp_err

    from simpleloop.loop.runner import LoopRunner
    from simpleloop.train.batch import TrainAttention, TrainBatch, resolve_kernel
    from simpleloop.train.model_io import build_model

    _, _, loop = _setup(tmp_path, case)
    _move(loop, seed=13, scale=0.4)
    prompt = random_prompts(1, 48, 48, seed=5)[0]
    fp32 = full_logits(_eng(loop, "torch_native", "float32", max_loops=3), prompt, 3)
    bf16 = full_logits(_eng(loop, max_loops=3), prompt, 3)

    def train_logits(dtype, kernel, backward=False):
        model, _, _ = build_model(loop, device="cuda", dtype=dtype)
        b = TrainBatch.from_sequences([prompt], model.cache_layout, TrainAttention(kernel), device="cuda")
        with torch.enable_grad():
            states = LoopRunner().run_train(model, b, 3)
            logits = model.compute_logits(model.coda(states[-1], b)).float()
            if backward:
                logits.logsumexp(-1).mean().backward()
        return logits.detach().cpu(), model

    ours32, _ = train_logits(torch.float32, "sdpa")
    assert float((ours32 - fp32).abs().max()) <= 1e-4 * float(fp32.abs().max()), float((ours32 - fp32).abs().max())
    kernel = resolve_kernel("auto", torch.device("cuda"), torch.bfloat16, 64)
    ours16, model = train_logits(torch.bfloat16, kernel, backward=True)
    kl_e, mean_e = _logp_err(fp32, bf16)
    kl_t, mean_t = _logp_err(fp32, ours16)
    assert kl_t <= 2.5 * kl_e + 1e-4 and mean_t <= 2.5 * mean_e + 1e-3, (kl_t, kl_e, mean_t, mean_e)
    loop_params = [(n, p) for n, p in model.named_parameters() if ".loop_" in n]
    assert loop_params
    for n, p in loop_params:
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0, n


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
@pytest.mark.parametrize("case", ["window", "restart"])
def test_fsdp2_ranks_at_different_depths(tmp_path, case):
    """FSDP2, two ranks, one at depth 1 and the other at depth 3 in turns (retrofit loss, dense teacher): the
    window / token / message gates live in the layer units and only depth 3 reaches them. No hang, one
    collective of each kind per unit and step, gradients and parameters equal a one-rank run (float32). Step 0's
    reduced gradients (the same parameters on both sides) agree to 1e-4 of the largest entry; a wrong or missing
    rank contribution is O(1). Later steps start from parameters that already differ where AdamW's first step,
    lr x sign(g), met a gradient entry near zero whose sign the summation order flipped; the message gates start at
    zero, so their down projection's first gradient depends on exactly those entries. A run on B200 measured
    the two-rank error per step as 4e-6 / 7.6e-4 / 7.0e-4 for restart, 5e-6 / 2.8e-5 / 3.9e-5 for the window case,
    and 4e-6 / 1.6e-4 / 1.3e-4 for the base test's plain retrofit in base-r19 and this tree alike (repeatable
    within a job, 1.0e-4 to 1.6e-4 across jobs, so that test's 1e-4 bound fails on base-r19 too), hence 2e-3 for
    steps 1 and 2."""
    import json
    import os
    import subprocess
    import sys

    from test_retrofit import _write, qwen3_checkpoint, qwen3_config
    from test_train import _write_data
    from test_train_gpu import REPO, _rank_errors

    from simpleloop.train.retrofit import retrofit

    cfg = qwen3_config()
    dense = _write(tmp_path / "dense", cfg, qwen3_checkpoint(cfg))
    ckpt = str(tmp_path / "loop")
    retrofit(dense, ckpt, (2, 4), loops=2, max_loops=3, gate_init=0.0 if case == "restart" else 0.1, **CASES[case])
    data = _write_data(tmp_path / "train.bin", n=20000)
    script = os.path.join(REPO, "scripts", "check_train_fsdp.py")
    env = {**os.environ, "PYTHONPATH": REPO}
    port = 29651 + 4 * sorted(CASES).index(case)

    def run(nproc, accum, out, port):
        cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={nproc}", "--master_port", str(port),
               script, "--ckpt", ckpt, "--data", data, "--out", str(out), "--accum", str(accum), "--depth", "fixed:3",
               "--override", "1:0.5", "--steps", "3", "--loss", "retrofit", "--teacher", dense]
        res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
        assert res.returncode == 0, _rank_errors(res.stderr)
        return json.loads(next(x for x in res.stdout.splitlines() if x.startswith("RESULT "))[7:])

    two = run(2, 1, tmp_path / "two.pt", port)
    for step in two["steps"]:
        assert step["all_gather"] == two["units"] and step["reduce_scatter"] == two["units"], step
    run(1, 2, tmp_path / "one.pt", port + 1)
    ga, gb = torch.load(str(tmp_path / "two.pt") + ".grads"), torch.load(str(tmp_path / "one.pt") + ".grads")
    assert len(ga) == len(gb) == 3
    for step, (x, y) in enumerate(zip(ga, gb)):
        assert set(x) == set(y), step
        for k in x:
            err = float((x[k] - y[k]).abs().max() / y[k].abs().max().clamp_min(1e-12))
            assert err < (1e-4 if step == 0 else 2e-3), (step, k, err)
    pa, pb = torch.load(tmp_path / "two.pt"), torch.load(tmp_path / "one.pt")
    for k in pa:
        assert float((pa[k] - pb[k]).abs().max()) < 2e-2 * max(float(pb[k].abs().max()), 1e-6), k
    grads = torch.load(str(tmp_path / "two.pt") + ".grads")
    key = "loop_messages" if case == "restart" else "loop_window_gate"
    assert any(key in k and float(v.abs().max()) > 0 for g in grads for k, v in g.items()), key
