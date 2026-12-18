"""The losses run the LM head on the labelled tokens only (simpleloop/train/losses.py: ``LossContext.exit_rows``):
every loss kind gives the loss, metrics and gradients of the implementation before that change
(the head on every token, chunks of all rows recomputed in backward; kept here as the reference) within float32
rounding, at depth 1 and deeper, with and without a teacher, on models whose coda is nothing (Ouro), a norm
(Nanbeige) or attention layers (Dory, whose logits are fp32 with a trained scale). SFT-like batches: prompt spans,
documents' last tokens and a padding sequence labelled -100. CPU, float32."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from conftest import CONFIGS, VOCAB, checkpoint_for
from simpleloop.loop.runner import LoopRunner
from simpleloop.train.batch import TrainAttention, TrainBatch
from simpleloop.train.losses import (FinalCE, LossContext, PerLoopCE, RetrofitLoss, TeacherOutput, chunked_ce,
                                     loss_from_spec)
from simpleloop.train.model_io import build_model


# ------------------------------------------------------- the implementation before the change (all rows)
def _old_chunked(fn, chunk, labels, *tensors):
    n = (labels != -100).sum().clamp(min=1)
    total = None
    for s in range(0, labels.shape[0], chunk):
        args = [t[s : s + chunk] for t in tensors] + [labels[s : s + chunk]]
        part = checkpoint(fn, *args, use_reentrant=False) if torch.is_grad_enabled() else fn(*args)
        total = part if total is None else total + part
    return total / n


def _old_ce_sum(hidden, labels, logits_fn):
    return F.cross_entropy(logits_fn(hidden), labels, ignore_index=-100, reduction="sum")


def _old_kl_sum(hidden, t_hidden, labels, logits_fn, t_logits_fn):
    logp = F.log_softmax(logits_fn(hidden), -1)
    with torch.no_grad():
        logq = F.log_softmax(t_logits_fn(t_hidden), -1)
    kl = (logq.exp() * (logq - logp)).sum(-1)
    return (kl * (labels != -100)).sum()


def _old_ce_kl_sum(hidden, t_hidden, labels, logits_fn, t_logits_fn):
    logp = F.log_softmax(logits_fn(hidden), -1)
    ce = F.nll_loss(logp, labels, ignore_index=-100, reduction="sum")
    with torch.no_grad():
        logq = F.log_softmax(t_logits_fn(t_hidden), -1)
    kl = (logq.exp() * (logq - logp)).sum(-1)
    return torch.stack([ce, (kl * (labels != -100)).sum()])


class OldContext(LossContext):
    """``LossContext`` as it was: every term over every token's exit."""

    def ce(self, r):
        return _old_chunked(lambda h, lab: _old_ce_sum(h, lab, self.logits), self.chunk, self.batch.labels,
                            self.exit_hidden(r))

    def ce_and_kl(self, r):
        t_logits = lambda x: self.teacher.logits_fn(x).float()  # noqa: E731
        both = _old_chunked(lambda h, th, lab: _old_ce_kl_sum(h, th, lab, self.logits, t_logits), self.chunk,
                            self.batch.labels, self.exit_hidden(r), self.teacher.hidden)
        return both[0], both[1]

    def kl_to_teacher(self, r):
        t_logits = lambda x: self.teacher.logits_fn(x).float()  # noqa: E731
        return _old_chunked(lambda h, th, lab: _old_kl_sum(h, th, lab, self.logits, t_logits), self.chunk,
                            self.batch.labels, self.exit_hidden(r), self.teacher.hidden)


# ------------------------------------------------------------------------------------- helpers
ARCHS = ["ouro", "nanbeige", "dory"]


def _model(arch, scale=1.0):
    cfg = CONFIGS[arch]()
    model, _, spec = build_model(config=cfg, load=False, device="cpu")
    model.load_weights(checkpoint_for(arch, cfg).items())
    if scale != 1.0:  # (a different model: the teacher)
        with torch.no_grad():
            for p in model.parameters():
                p.mul_(scale)
    return model, spec


def _sft_batch(model, seed=0, labelled=True):
    """Documents with a prompt (labels -100) and a response (the next token), -100 at each document's last
    token, and a padding sequence with no label at all; ``labelled=False``: no label anywhere."""
    g = torch.Generator().manual_seed(seed)
    seqs, labels = [], []
    for n, p in ((13, 4), (9, 0), (17, 9), (6, 2)):
        ids = torch.randint(1, VOCAB, (n,), generator=g).tolist()
        lab = ids[1:] + [-100]
        lab[:p] = [-100] * p
        seqs.append(ids)
        labels.append(lab if labelled else [-100] * n)
    seqs.append([0] * 5)
    labels.append([-100] * 5)
    return TrainBatch.from_sequences(seqs, model.cache_layout, TrainAttention("sdpa"), labels=labels)


def _teacher_output(teacher, batch, depth):
    with torch.no_grad():
        tb = batch.replace(state=type(batch.state)())
        states = LoopRunner().run_train(teacher, tb, depth, keep_states=False)
        return TeacherOutput(teacher.coda(states[-1], tb), teacher.compute_logits)


def _run(model, batch, depth, loss_fn, teacher, chunk, ctx_cls):
    model.zero_grad(set_to_none=True)
    states = LoopRunner().run_train(model, batch, depth)
    ctx = ctx_cls(model, batch, states, depth, 0, teacher, chunk)
    loss, metrics = loss_fn(ctx)
    loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return float(loss.detach()), {k: float(v) for k, v in metrics.items()}, grads


def _close(a, b, tol=1e-5):
    return float((a - b).abs().max()) <= tol * max(float(b.abs().max()), 1e-6)


LOSSES = {
    "final": lambda: FinalCE(),
    "per_loop": lambda: PerLoopCE([0.5, 0.25, 1.0]),
    "retrofit_teacher": lambda: RetrofitLoss(exits={1: 0.3}, kd=0.1, kd_exit=1),  # CE + KL from one evaluation
    "retrofit_kd_exit2": lambda: loss_from_spec("retrofit:exit1=0.3,kd=0.2,kd_exit=2"),  # CE and KL apart at exit 2
    "retrofit_no_teacher": lambda: RetrofitLoss(exits={1: 0.3}, kd=0.0),
}


# --------------------------------------------------------------------------------------- tests
@pytest.mark.parametrize("kind", sorted(LOSSES))
@pytest.mark.parametrize("arch", ARCHS)
def test_labelled_rows_give_the_old_loss_and_gradients(arch, kind):
    model, spec = _model(arch)
    batch = _sft_batch(model)
    n = int((batch.labels != -100).sum())
    assert 0 < n < batch.num_tokens and torch.equal(batch.label_rows, (batch.labels != -100).nonzero().squeeze(1))
    teacher = _model(arch, 1.05)[0] if kind in ("retrofit_teacher", "retrofit_kd_exit2") else None
    for depth in sorted({spec.min_loops, 2, spec.max_loops}):
        tout = _teacher_output(teacher, batch, depth) if teacher is not None else None
        for chunk in (5, 8192):  # several chunks (5 rows; the new path's chunks are balanced), one chunk
            new = _run(model, batch, depth, LOSSES[kind](), tout, chunk, LossContext)
            old = _run(model, batch, depth, LOSSES[kind](), tout, chunk, OldContext)
            assert new[0] == pytest.approx(old[0], rel=1e-5), (depth, chunk)
            assert new[1].keys() == old[1].keys()
            for k in old[1]:
                assert new[1][k] == pytest.approx(old[1][k], rel=1e-5), (depth, chunk, k)
            assert new[2].keys() == old[2].keys(), (depth, chunk)
            for k in old[2]:
                assert _close(new[2][k], old[2][k]), (depth, chunk, k, float((new[2][k] - old[2][k]).abs().max()))
            if tout is not None:
                assert any(k.startswith("kl_exit") and v > 0 for k, v in new[1].items())


@pytest.mark.parametrize("arch", ARCHS)
def test_evaluation_loss_equals_the_old_one(arch):
    """Without autograd (``LoopTrainer.evaluate``)."""
    model, spec = _model(arch)
    batch = _sft_batch(model, seed=3)
    with torch.no_grad():
        states = LoopRunner().run_train(model, batch, spec.max_loops)
        for chunk in (3, 8192):
            new = LossContext(model, batch, states, spec.max_loops, 0, None, chunk).ce(spec.max_loops)
            old = OldContext(model, batch, states, spec.max_loops, 0, None, chunk).ce(spec.max_loops)
            assert float(new) == pytest.approx(float(old), rel=1e-6)


def test_a_micro_batch_without_labels_has_zero_loss_and_zero_gradients():
    model, spec = _model("ouro")
    batch = _sft_batch(model, labelled=False)
    assert batch.label_rows.numel() == 0
    new = _run(model, batch, 2, FinalCE(), None, 8192, LossContext)
    old = _run(model, batch, 2, FinalCE(), None, 8192, OldContext)
    assert new[0] == old[0] == 0.0
    assert new[2].keys() == old[2].keys() and all(float(g.abs().max()) == 0 for g in new[2].values())


def test_chunked_ce_of_unfiltered_rows_skips_the_unlabelled_ones():
    """``chunked_ce`` itself still means the mean over the rows not labelled -100 of what it is given."""
    g = torch.Generator().manual_seed(1)
    h = torch.randn(23, 8, generator=g, requires_grad=True)
    w = torch.randn(11, 8, generator=g, requires_grad=True)
    labels = torch.randint(0, 11, (23,), generator=g)
    labels[3:9] = -100
    got = chunked_ce(h, labels, lambda x: x @ w.T, chunk=4)
    got.backward()
    gh, gw = h.grad.clone(), w.grad.clone()
    h.grad = w.grad = None
    ref = F.cross_entropy(h @ w.T, labels, ignore_index=-100)
    ref.backward()
    assert float(got) == pytest.approx(float(ref), rel=1e-6)
    assert _close(gh, h.grad, 1e-6) and _close(gw, w.grad, 1e-6) and float(gh[3:9].abs().max()) == 0


def test_trainer_batches_carry_the_labelled_rows_and_the_head_is_counted_on_them(tmp_path):
    """``make_batch`` computes ``label_rows`` on the host; the MFU counts the LM head on those rows only."""
    import numpy as np

    from test_train import _trainer, _write_checkpoint
    from test_train_chat_data import _packed_file

    cfg = CONFIGS["ouro"]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", cfg)
    path, *_ = _packed_file(tmp_path, [13, 9, 17, 6, 21, 11, 8], [4, 0, 9, 2, 10, 3, 1])
    tr = _trainer(tmp_path, ckpt, path, "out", tokens_per_micro=48, max_seq_len=24, depth="fixed:2", grad_accum=1,
                  steps=1)
    try:
        mb = tr.data.micro_batch(0)
        batch = tr.make_batch(mb)
        want = np.flatnonzero(np.asarray(mb.labels) != -100)
        assert 0 < len(want) < batch.num_tokens and batch.label_rows.tolist() == want.tolist()
        every = batch.replace(label_rows=torch.arange(batch.num_tokens - batch.num_pad))
        head = cfg["vocab_size"] * cfg["hidden_size"] * tr._head_mult
        extra = tr._micro_batch_flops(every, 1, False) - tr._micro_batch_flops(batch, 1, False)
        assert extra == pytest.approx(head * (batch.num_tokens - batch.num_pad - len(want)))
        m = tr.train_step()
        assert np.isfinite(m["loss"]) and m["loss"] > 0
    finally:
        tr.close()
