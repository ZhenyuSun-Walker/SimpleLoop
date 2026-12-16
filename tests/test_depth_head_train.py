"""Depth-head training (train/depth_head.py) and head files (loop/depth_head.py): the fit's refused splits and
reported accuracies, the decision window a head records, the export into a new directory only, and an exported
checkpoint read back as a head. CPU, synthetic tables (no model is built)."""

from __future__ import annotations

import json
import os
import stat

import pytest
import torch

from simpleloop.loop.depth_head import (HEAD_FILE, DepthHead, DepthHeadConfig, decide, read_head_file, save_head_file,
                                        window_mismatch)
from simpleloop.train.depth_head import export_checkpoint, fit_head, head_scores

HIDDEN = 4


def _table(n=80, K=3, window=None, seed=0) -> dict:
    """Features [n, 2 x HIDDEN]; depth 2 helps the rows with a positive feature 0, depth 3 helps none."""
    g = torch.Generator().manual_seed(seed)
    feats = torch.randn(n, 2 * HIDDEN, generator=g)
    gain = (feats[:, 0] > 0).float()
    losses = torch.stack([torch.full((n,), 2.0), 2.0 - 0.3 * gain, 2.0 - 0.3 * gain][:K], 1)
    t = {"features": feats, "losses": losses, "max_loops": K, "hidden_size": HIDDEN}
    if window is not None:
        t["window"] = window
    return t


def _head(K=3, k_min=1, tau=0.5, window=None, hidden=HIDDEN, seed=1) -> DepthHead:
    head = DepthHead(DepthHeadConfig(max_loops=K, k_min=k_min, tau=tau, window=window), hidden)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        head.weight.copy_(torch.randn(head.weight.shape, generator=g))
        head.bias.copy_(torch.randn(head.bias.shape, generator=g))
    return head


def _model(path, hidden=HIDDEN, shards=None) -> str:
    """A checkpoint directory as far as the export reads it: config.json and weight files (never loaded)."""
    os.makedirs(path)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump({"hidden_size": hidden, "loop_config": {"max_loops": 3}, "name": os.path.basename(path)}, f)
    if shards:
        for fn in shards:
            with open(os.path.join(path, fn), "wb") as f:
                f.write(os.path.basename(path).encode())
        with open(os.path.join(path, "model.safetensors.index.json"), "w") as f:
            json.dump({"weight_map": {f"w{i}": fn for i, fn in enumerate(shards)}}, f)
    else:
        with open(os.path.join(path, "model.safetensors"), "wb") as f:
            f.write(os.path.basename(path).encode())
    return str(path)


# ------------------------------------------------------------------------------------------------- T10: the fit
@pytest.mark.parametrize("n,val_frac", [(0, 0.15), (1, 0.15), (3, 0.15), (3, 0.5), (2, 0.5)])
def test_a_fit_without_held_out_rows_or_two_training_rows_is_refused(n, val_frac):
    """T10: 3 examples at val_frac 0.15 gave no held-out row (the penalty was chosen on 0 / 0, nan) and one training
    row a standard deviation of nan; refused with the sizes, never a head of nan."""
    with pytest.raises(ValueError, match="held-out"):
        fit_head(_table(n=n), val_frac=val_frac)


@pytest.mark.parametrize("val_frac", [0.0, 1.0, -0.1, 1.5])
def test_val_frac_outside_the_open_interval_is_refused(val_frac):
    with pytest.raises(ValueError, match="val_frac"):
        fit_head(_table(), val_frac=val_frac)


def test_the_smallest_valid_split_and_a_single_label_give_finite_heads():
    head, rep = fit_head(_table(n=4), val_frac=0.25)
    assert (rep["n_val"], rep["n_train"]) == (1, 3)
    assert torch.isfinite(head.weight).all() and torch.isfinite(head.bias).all()
    t = _table(n=40)
    t["losses"] = torch.full_like(t["losses"], 2.0)  # (no depth helps: every label 0)
    head, rep = fit_head(t, delta=0.0)
    assert torch.isfinite(head.weight).all() and torch.isfinite(head.bias).all()
    assert all(o["positive_rate"] == 0.0 for o in rep["outputs"])
    t["features"][3, 1] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        fit_head(t)


def test_the_reported_accuracy_follows_the_head_threshold():
    """T10: the reported val_acc counted a continue at score > 0.5, the engine continues at score >= tau; the
    report gives val_acc_tau (the engine's rule: a score equal to tau continues) and val_acc_0.5 by name. Both
    against the held-out scores recomputed by hand."""
    from simpleloop.train.depth_head import _class_weights, _logreg, depth_labels

    t = _table(n=200)
    feats, y = t["features"].float(), depth_labels(t["losses"], 1, 0.02)[:, 0]
    perm = torch.randperm(200, generator=torch.Generator().manual_seed(3))
    val, tr = perm[:50], perm[50:]
    mu, sd = feats[tr].mean(0), feats[tr].std(0).clamp(min=1e-6)
    yt = y[tr].double()
    u, b = _logreg(((feats[tr] - mu) / sd).double(), yt, _class_weights(yt), 0.1)
    s = torch.sigmoid(((feats[val] - mu) / sd).double() @ u + b)
    yv = y[val].double()
    accs = {}
    for tau in (0.5, 0.8):
        head, rep = fit_head(t, tau=tau, val_frac=0.25, seed=3, l2_grid=(0.1,))
        o = rep["outputs"][0]
        assert "val_acc" not in o and head.cfg.tau == tau
        assert o["val_acc_tau"] == float(((s >= tau).double() == yv).double().mean())
        assert o["val_acc_0.5"] == float(((s >= 0.5).double() == yv).double().mean())
        accs[tau] = o["val_acc_tau"]
    assert ((s >= 0.5) & (s < 0.8)).any() and accs[0.5] != accs[0.8]  # (the two thresholds decide differently here)
    cfg = DepthHeadConfig(max_loops=3, k_min=1, tau=0.8)
    assert decide([0.8, 0.0], cfg) == 2 and decide([0.79, 0.0], cfg) == 1  # (a score equal to tau continues)


# ------------------------------------------------------------------------------------------ T09: decision window
def test_a_fitted_head_records_the_table_window_and_the_engine_can_compare():
    """T09: a table built on 16384-token windows gave a head that the engine applied on its chunked_prefill_size
    (8192 by default on some GPUs) without a word. The head now records the window, and window_mismatch names the
    difference (the engine-side warning is wired in model_runner)."""
    head, rep = fit_head(_table(window=16384))
    assert head.cfg.window == 16384 and rep["window"] == 16384
    assert window_mismatch(head.cfg, 16384) is None
    msg = window_mismatch(head.cfg, 8192)
    assert "16384" in msg and "8192" in msg and "--chunked-prefill-size 16384" in msg
    old, _ = fit_head(_table())  # (a table without its window: nothing recorded, nothing compared)
    assert old.cfg.window is None and window_mismatch(old.cfg, 8192) is None
    for bad in (0, -1, True, 16.0, "16"):
        with pytest.raises(ValueError, match="window"):
            DepthHeadConfig(max_loops=3, window=bad)
    assert DepthHeadConfig.from_dict({"k_min": 1, "window": 64}, 3).window == 64


def test_a_head_without_a_window_writes_no_window_field():
    """A head's configuration always carried ``"window"`` (``null`` when none was recorded), and builds before the
    field refuse fields they do not know: a head without a window is written as before now."""
    assert "window" not in DepthHeadConfig(max_loops=3).to_dict()
    assert DepthHeadConfig(max_loops=3, window=64).to_dict()["window"] == 64
    assert DepthHeadConfig.from_dict(DepthHeadConfig(max_loops=3).to_dict()) == DepthHeadConfig(max_loops=3)


def test_head_files_round_trip_the_window(tmp_path):
    head = _head(window=512)
    save_head_file(str(tmp_path / "h.safetensors"), head)
    cfg, tensors = read_head_file(str(tmp_path / "h.safetensors"))
    assert cfg == head.cfg and cfg.window == 512 and torch.equal(tensors["depth_head.weight"], head.weight)


# ------------------------------------------------------------------------------------------------- T05: export
def test_export_writes_a_new_directory_only(tmp_path):
    """T05: an export into the directory of an earlier one kept that export's links (another model's weights under
    the new head). The export is refused into a directory with files in it and into the source; a fresh one links to
    the source it was given."""
    a, b = _model(tmp_path / "model_a"), _model(tmp_path / "model_b")
    head = str(tmp_path / "head.safetensors")
    save_head_file(head, _head())
    out = str(tmp_path / "exported")
    export_checkpoint(a, head, out)
    assert os.path.realpath(os.path.join(out, "model.safetensors")) == os.path.join(os.path.realpath(a),
                                                                                    "model.safetensors")
    before = sorted(os.listdir(out))
    for model, target, match in ((b, out, "not an empty directory"), (a, a, "source checkpoint itself")):
        with pytest.raises(ValueError, match=match):
            export_checkpoint(model, head, target)
    assert sorted(os.listdir(out)) == before
    assert os.path.realpath(os.path.join(out, "model.safetensors")).startswith(os.path.realpath(a))
    os.makedirs(tmp_path / "empty")
    export_checkpoint(b, head, str(tmp_path / "empty"))
    assert open(tmp_path / "empty" / "model.safetensors", "rb").read() == b"model_b"
    assert json.loads((tmp_path / "empty" / "config.json").read_text())["name"] == "model_b"


def test_an_export_gets_the_mode_of_a_directory_made_in_place(tmp_path):
    """An export is written into a directory of its own and renamed into place. ``mkdtemp`` makes that directory 0700
    whatever the umask, so the export was readable by its owner only (not by the group, nor by a server running as
    another user); a chmod after it cleared a setgid parent's bit. It is made as ``os.makedirs`` makes one now; the
    trainer's and the retrofit's exports use the same ``staging_dir``."""
    from simpleloop.train.model_io import staging_dir

    a = _model(tmp_path / "model")
    head = str(tmp_path / "head.safetensors")
    save_head_file(head, _head())
    old = os.umask(0o027)
    try:
        os.makedirs(tmp_path / "in_place")
        out = export_checkpoint(a, head, str(tmp_path / "exported"))
        tmp = staging_dir(str(tmp_path), "x")
    finally:
        os.umask(old)
    want = stat.S_IMODE(os.stat(tmp_path / "in_place").st_mode)
    assert want & 0o777 == 0o750  # (the group can read it; a setgid basetemp adds its bit)
    assert stat.S_IMODE(os.stat(out).st_mode) == want and stat.S_IMODE(os.stat(tmp).st_mode) == want
    shared = tmp_path / "shared"  # (group-shared storage: setgid, so files take the directory's group)
    shared.mkdir()
    os.chmod(shared, 0o2770)
    if os.stat(shared).st_mode & stat.S_ISGID:  # (where the filesystem keeps the bit)
        assert os.stat(staging_dir(str(shared), "y")).st_mode & stat.S_ISGID


def test_export_checks_the_head_and_the_index_before_renaming(tmp_path):
    a = _model(tmp_path / "sharded", shards=["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"])
    head = str(tmp_path / "head.safetensors")
    save_head_file(head, _head())
    out = export_checkpoint(a, head, str(tmp_path / "ok"))
    idx = json.loads(open(os.path.join(out, "model.safetensors.index.json")).read())["weight_map"]
    assert idx["depth_head.weight"] == idx["depth_head.bias"] == HEAD_FILE and idx["w1"].endswith("00002.safetensors")
    wide = str(tmp_path / "wide.safetensors")
    save_head_file(wide, _head(hidden=HIDDEN * 2))
    with pytest.raises(ValueError, match="hidden size"):
        export_checkpoint(a, wide, str(tmp_path / "bad1"))
    os.remove(os.path.join(a, "model-00002-of-00002.safetensors"))  # (an index naming a file that is not there)
    with pytest.raises(FileNotFoundError):
        export_checkpoint(a, head, str(tmp_path / "bad2"))
    assert sorted(n for n in os.listdir(tmp_path) if n.startswith("bad")) == []


# ------------------------------------------------------------------------- T15: an export read back as a head
def test_an_exported_checkpoint_reads_back_as_a_head(tmp_path):
    """T15: the export wrote depth_head.safetensors without the metadata a head file carries, so ``depth_head=``
    the export (directory or file) failed. Both read now, with the configuration the export's config.json
    declares; an earlier export (no metadata) reads from that declaration; a file and a declaration that differ
    are refused."""
    from safetensors.torch import save_file

    a = _model(tmp_path / "model")
    h = _head(tau=0.7, window=256)
    head = str(tmp_path / "head.safetensors")
    save_head_file(head, h)
    out = export_checkpoint(a, head, str(tmp_path / "exported"))
    for path in (out, os.path.join(out, HEAD_FILE)):
        cfg, tensors = read_head_file(path)
        assert cfg == h.cfg and torch.equal(tensors["depth_head.bias"], h.bias)
    declared = json.loads(open(os.path.join(out, "config.json")).read())["loop_config"]["depth_head"]
    assert DepthHeadConfig.from_dict(declared) == h.cfg
    # an export written before heads carried their metadata: tensors only, the declaration in config.json
    os.remove(os.path.join(out, HEAD_FILE))
    save_file(h.state_tensors(), os.path.join(out, HEAD_FILE))
    cfg, _ = read_head_file(out)
    assert cfg == h.cfg
    with open(os.path.join(out, "config.json")) as f:
        c = json.load(f)
    c["loop_config"]["depth_head"]["tau"] = 0.2
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(c, f)
    assert read_head_file(out)[0].tau == 0.2  # (the declaration is all there is)
    save_head_file(os.path.join(out, HEAD_FILE), h)  # (metadata tau 0.7 against a declared 0.2)
    with pytest.raises(ValueError, match="differs"):
        read_head_file(out)
    loose = tmp_path / "loose"
    loose.mkdir()
    save_file(h.state_tensors(), str(loose / HEAD_FILE))  # (no metadata, no config.json)
    with pytest.raises(ValueError, match="no depth_head configuration"):
        read_head_file(str(loose))
    scores = head_scores(h, torch.randn(5, 2 * HIDDEN))
    assert scores.shape == (5, h.cfg.num_outputs)
