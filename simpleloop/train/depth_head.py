"""Training a request-level depth head on a frozen backbone (``num_loops="auto"``, loop/depth_head.py).

Three steps, each a subcommand:

1. ``table``: one teacher-forced forward per example at the deepest depth K with every exit
   (``LoopRunner.run_train``): the mean cross-entropy of the example's continuation given its prompt after
   each depth, L^(t) for t = 1..K; the head's input features (the loop block's pass-1 output over the prompt,
   pooled as mean + last row, over the decision window: the prompt's first ``--window`` tokens, as the
   engine reads them); and zero-training readouts at the last prompt token (each exit's next-token margin
   and entropy, the loop block's output change between consecutive passes). Saved as one file: the
   (example x depth) loss table, to refit heads and thresholds without the backbone.
2. ``fit``: labels y_t = 1[min_{t' > t} L^(t') < L^(t) - delta] for t = k_min..K-1 (a deeper depth lowers the
   loss by more than delta); one logistic regression per t on the standardized features, binary
   cross-entropy with class weights (positives and negatives weigh the same in total) and an L2 penalty
   chosen on a held-out split, then refit on everything. The standardization is folded into the weights,
   so the served head is ``sigmoid(u_t . pool(z) + b_t)``. Writes ``depth_head.safetensors`` (its configuration
   records the table's decision window).
3. ``export``: a new checkpoint directory that carries the head: links to the source checkpoint's files, its
   ``config.json`` with ``loop_config.depth_head``, the head in ``depth_head.safetensors`` (a head file: the
   directory or the file also serve as ``depth_head``). The links point at the source's files on this machine.

    python -m simpleloop.train.depth_head table --model /models/Ouro-1.4B --data examples.jsonl --out table.pt
    python -m simpleloop.train.depth_head fit --table table.pt --out depth_head.safetensors --delta 0.02
    python -m simpleloop.train.depth_head export --model /models/Ouro-1.4B --head depth_head.safetensors \\
        --out /models/Ouro-1.4B-auto

Examples are JSON lines ``{"prompt": text or token ids, "continuation": text or token ids, "source": name}``
(a text prompt is tokenized as the engine tokenizes it; the continuation without special tokens).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import shutil
import time

import torch
import torch.nn.functional as F

from simpleloop.loop.depth_head import (HEAD_FILE, PREFIX, DepthHead, DepthHeadConfig, pool_features,
                                         read_head_file, save_head_file)
from simpleloop.train.model_io import staging_dir

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------ examples
def load_examples(path: str, tokenizer=None, limit: int | None = None) -> list[dict]:
    """JSON lines -> [{"prompt": ids, "continuation": ids, "source": str}] (texts tokenized)."""
    out = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            p, c = d["prompt"], d["continuation"]
            if isinstance(p, str):
                p = tokenizer.encode(p)
            if isinstance(c, str):
                c = tokenizer.encode(c, add_special_tokens=False) if _hf(tokenizer) else tokenizer.encode(c)
            if not p or not c:
                continue
            out.append({"prompt": list(p), "continuation": list(c), "source": d.get("source", ""), "id": d.get("id")})
            if limit and len(out) >= limit:
                break
    return out


def _hf(tok) -> bool:
    return hasattr(tok, "is_fast") or hasattr(tok, "add_special_tokens")


def batches(examples: list[dict], tokens_per_batch: int, max_len: int | None = None):
    """Index lists of examples packed up to ``tokens_per_batch`` tokens (an example longer than that alone)."""
    cur, n = [], 0
    for i, ex in enumerate(examples):
        m = len(ex["prompt"]) + len(ex["continuation"])
        if max_len is not None:
            m = min(m, max_len)
        if cur and n + m > tokens_per_batch:
            yield cur
            cur, n = [], 0
        cur.append(i)
        n += m
    if cur:
        yield cur


# --------------------------------------------------------------------------- table
@torch.no_grad()
def build_table(model_path: str, examples: list[dict], *, max_loops: int | None = None, window: int = 16384,
                tokens_per_batch: int = 32768, max_cont: int = 512, device: str = "cuda",
                dtype: torch.dtype = torch.bfloat16, attention: str = "auto", logits_chunk: int = 4096,
                allow_untrained: bool = False) -> dict:
    """The (example x depth) loss table, the head's features and the readouts (see the module docstring)."""
    from simpleloop.kernels import gemm

    if window < 1:
        raise ValueError(f"window must be >= 1 tokens, got {window}")

    # (the logits' row counts vary from batch to batch: cuBLAS, not a timing per new shape)
    with gemm.no_tuning() if torch.device(device).type == "cuda" else contextlib.nullcontext():
        return _build_table(model_path, examples, max_loops, window, tokens_per_batch, max_cont, device, dtype,
                            attention, logits_chunk, allow_untrained)


def _build_table(model_path, examples, max_loops, window, tokens_per_batch, max_cont, device, dtype, attention,
                 logits_chunk, allow_untrained) -> dict:
    from simpleloop.loop.runner import LoopRunner
    from simpleloop.train.batch import TrainAttention, TrainBatch, resolve_kernel
    from simpleloop.train.model_io import build_model

    dev = torch.device(device)
    model, config, spec = build_model(model_path, device=dev, dtype=dtype, max_loops=max_loops,
                                      allow_untrained=allow_untrained)
    model.eval().requires_grad_(False)
    K = max_loops or spec.max_loops
    head_dim = config.get("head_dim") or config.hidden_size // config.num_attention_heads
    attn = TrainAttention(resolve_kernel(attention, dev, dtype, head_dim))
    runner = LoopRunner()
    N = len(examples)
    hidden = None
    losses = torch.zeros(N, K, dtype=torch.float64)
    counts = torch.zeros(N, dtype=torch.int64)
    margin = torch.zeros(N, K)
    entropy = torch.zeros(N, K)
    delta = torch.zeros(N, max(K - 1, 0))
    feats = None
    t0, done = time.time(), 0
    for idx in batches(examples, tokens_per_batch):
        seqs, labels, plens = [], [], []
        for i in idx:
            p, c = examples[i]["prompt"], examples[i]["continuation"][:max_cont]
            seqs.append(p + c)
            # the last prompt token predicts the first continuation token, and so on; the prompt itself is not scored
            labels.append([-100] * (len(p) - 1) + c + [-100])
            plens.append(len(p))
        tb = TrainBatch.from_sequences(seqs, model.cache_layout, attn, dev, labels)
        states = runner.run_train(model, tb, K, keep_states=True)
        starts = tb.seq_starts
        # the head's input: pass 1 over the decision window of each prompt
        z1 = model.loop_output(states[0])
        wins = [min(pl, window) for pl in plens]
        sel = torch.cat([torch.arange(s, s + w, device=dev) for s, w in zip(starts, wins)])
        f = pool_features(z1[sel], wins).cpu()
        if feats is None:
            hidden = z1.shape[-1]
            feats = torch.zeros(N, 2 * hidden)
        feats[idx] = f
        last = torch.tensor([s + pl - 1 for s, pl in zip(starts, plens)], device=dev)
        lab = tb.labels
        rows = (lab != -100).nonzero().squeeze(-1)
        owner = torch.repeat_interleave(torch.arange(len(idx), device=dev),
                                        torch.tensor([len(s) for s in seqs], device=dev))[rows]
        counts[idx] = torch.bincount(owner, minlength=len(idx)).cpu()
        prev = None
        for r in range(1, K + 1):
            h = model.coda(states[r - 1], tb)
            sums = torch.zeros(len(idx), dtype=torch.float64, device=dev)
            for a in range(0, rows.numel(), logits_chunk):
                rr = rows[a : a + logits_chunk]
                ce = F.cross_entropy(model.compute_logits(h[rr]).float(), lab[rr], reduction="none")
                sums.index_add_(0, owner[a : a + logits_chunk], ce.double())
            losses[idx, r - 1] = (sums / counts[idx].to(dev).clamp(min=1)).cpu()
            probs = torch.softmax(model.compute_logits(h[last]).float(), -1)
            top = probs.topk(2, dim=-1).values
            margin[idx, r - 1] = (top[:, 0] - top[:, 1]).cpu()
            entropy[idx, r - 1] = -(probs * probs.clamp(min=1e-30).log()).sum(-1).cpu()
            zr = model.loop_output(states[r - 1])[last].float()
            if prev is not None:
                delta[idx, r - 2] = (1 - F.cosine_similarity(zr, prev, dim=-1)).cpu()
            prev = zr
        del states
        done += len(idx)
        if done == len(idx) or done % 2000 < len(idx) or done == N:
            logger.info("table: %d / %d examples, %.0f s", done, N, time.time() - t0)
    return {
        "losses": losses, "counts": counts, "features": feats,
        "readouts": {"margin": margin, "entropy": entropy, "delta": delta},
        "sources": [ex["source"] for ex in examples], "ids": [ex.get("id") for ex in examples],
        "prompt_lens": [len(ex["prompt"]) for ex in examples],
        "model": os.path.abspath(model_path) if os.path.isdir(model_path) else model_path,
        "max_loops": K, "window": window, "hidden_size": hidden, "max_cont": max_cont,
    }


# ----------------------------------------------------------------------------- fit
def depth_labels(losses: torch.Tensor, k_min: int, delta: float) -> torch.Tensor:
    """[N, K - k_min]: y_t = 1 if some deeper depth t' > t has a loss below L^(t) - delta (t = k_min..K-1)."""
    K = losses.shape[1]
    cols = []
    for t in range(k_min, K):
        deeper = losses[:, t:].min(dim=1).values  # depths t+1 .. K (columns t .. K-1)
        cols.append((deeper < losses[:, t - 1] - delta).float())
    return torch.stack(cols, 1) if cols else torch.zeros(losses.shape[0], 0)


def auc(scores: torch.Tensor, y: torch.Tensor) -> float:
    """Area under the ROC curve (ties counted half); nan with one class only."""
    pos, neg = scores[y > 0.5], scores[y <= 0.5]
    if not len(pos) or not len(neg):
        return float("nan")
    allv = torch.cat([pos, neg])
    order = allv.argsort()
    ranks = torch.empty_like(allv, dtype=torch.float64)
    ranks[order] = torch.arange(1, len(allv) + 1, dtype=torch.float64)
    # average ranks of ties
    uniq, inv = torch.unique(allv, return_inverse=True)
    mean_rank = torch.zeros(len(uniq), dtype=torch.float64).index_add_(0, inv, ranks)
    mean_rank /= torch.bincount(inv, minlength=len(uniq)).double()
    r = mean_rank[inv][: len(pos)].sum()
    return float((r - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _logreg(X: torch.Tensor, y: torch.Tensor, w: torch.Tensor, l2: float, iters: int = 200) -> tuple[torch.Tensor, torch.Tensor]:
    """Weighted logistic regression with an L2 penalty on the weights (L-BFGS, full batch)."""
    u = torch.zeros(X.shape[1], dtype=X.dtype, device=X.device, requires_grad=True)
    b = torch.zeros((), dtype=X.dtype, device=X.device, requires_grad=True)
    opt = torch.optim.LBFGS([u, b], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")
    wsum = w.sum()

    def closure():
        opt.zero_grad()
        loss = (F.binary_cross_entropy_with_logits(X @ u + b, y, reduction="none") * w).sum() / wsum + l2 * u.pow(2).sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        opt.step(closure)
    return u.detach(), b.detach()


def _class_weights(y: torch.Tensor) -> torch.Tensor:
    n, npos = len(y), float(y.sum())
    nneg = n - npos
    if npos == 0 or nneg == 0:
        return torch.ones_like(y)
    return torch.where(y > 0.5, n / (2 * npos), n / (2 * nneg))


def fit_head(table: dict, *, k_min: int = 1, delta: float = 0.02, tau: float = 0.5, l2_grid=(1e-3, 1e-2, 1e-1, 1.0, 10.0),
             val_frac: float = 0.15, seed: int = 0, train_mask: torch.Tensor | None = None,
             class_weights: bool = True, max_loops: int | None = None, device: str = "cpu") -> tuple[DepthHead, dict]:
    """Fit the head on ``table`` (rows of ``train_mask`` only, if given). Returns (head, report).
    ``max_loops``: a head over depths k_min..max_loops only (default: the table's K), e.g. k_min = 2 and
    max_loops = 3 for a head that chooses between depths 2 and 3. The head's configuration records the table's
    decision window. Each output's report gives the held-out accuracy at the head's threshold
    (``val_acc_tau``: continue when the score is at least ``tau``, as the engine decides) and at 0.5
    (``val_acc_0.5``)."""
    feats = table["features"].float()
    K = max_loops or int(table["max_loops"])
    if not k_min < K <= int(table["max_loops"]):
        raise ValueError(f"need k_min < max_loops <= the table's {table['max_loops']} (k_min={k_min}, max_loops={K})")
    losses = table["losses"][:, :K].float()
    window = table.get("window")
    cfg = DepthHeadConfig(max_loops=K, k_min=k_min, tau=tau, window=None if window is None else int(window))
    idx = torch.arange(len(feats)) if train_mask is None else train_mask.nonzero().squeeze(-1)
    if not 0.0 < val_frac < 1.0:
        raise ValueError(f"val_frac must lie in (0, 1), got {val_frac}")
    g = torch.Generator().manual_seed(seed)
    perm = idx[torch.randperm(len(idx), generator=g)]
    n_val = int(round(val_frac * len(perm)))
    # (no held-out row: the penalty is chosen on an empty mean; one training row: no standard deviation)
    if n_val < 1 or len(perm) - n_val < 2:
        raise ValueError(f"{len(perm)} examples give {n_val} held-out and {len(perm) - n_val} training rows at "
                         f"val_frac={val_frac}: at least 1 and 2 are needed (more examples, or another val_frac)")
    if not (torch.isfinite(feats[idx]).all() and torch.isfinite(losses[idx]).all()):
        raise ValueError("the table's features or losses hold non-finite values")
    val, tr = perm[:n_val], perm[n_val:]
    Y = depth_labels(losses, k_min, delta)
    dev = torch.device(device)
    head = DepthHead(cfg, feats.shape[1] // 2)
    report = {"k_min": k_min, "max_loops": K, "delta": delta, "tau": tau, "class_weights": class_weights, "n_train": len(tr),
              "n_val": len(val), "window": cfg.window, "outputs": []}
    for j, t in enumerate(range(k_min, K)):
        y = Y[:, j]

        def fit(rows, l2):
            mu = feats[rows].mean(0)
            sd = feats[rows].std(0).clamp(min=1e-6)
            X = ((feats[rows] - mu) / sd).double().to(dev)
            yy = y[rows].double().to(dev)
            u, b = _logreg(X, yy, _class_weights(yy) if class_weights else torch.ones_like(yy), l2)
            return mu, sd, u.cpu(), b.cpu()

        def scores(model, rows):
            mu, sd, u, b = model
            return torch.sigmoid(((feats[rows] - mu) / sd).double() @ u + b)

        best = None
        for l2 in l2_grid:
            m = fit(tr, l2)
            s = scores(m, val)
            yv = y[val].double()
            wv = _class_weights(yv) if class_weights else torch.ones_like(yv)
            bce = float((F.binary_cross_entropy(s.clamp(1e-7, 1 - 1e-7), yv, reduction="none") * wv).sum() / wv.sum())
            res = {"l2": l2, "val_bce": bce, "val_auc": auc(s, yv),
                   "val_acc_tau": float(((s >= tau).double() == yv).double().mean()),
                   "val_acc_0.5": float(((s >= 0.5).double() == yv).double().mean())}
            if best is None or bce < best[0]["val_bce"]:
                best = (res, m)
        mu, sd, u, b = fit(idx, best[0]["l2"])  # refit on every training row with the chosen penalty
        with torch.no_grad():
            head.weight[j] = (u / sd.double()).float()
            head.bias[j] = float(b - (u / sd.double()) @ mu.double())
        report["outputs"].append({"t": t, "positive_rate": float(y[idx].mean()), **best[0]})
    if not (torch.isfinite(head.weight).all() and torch.isfinite(head.bias).all()):
        raise ValueError("the fitted head has non-finite parameters")
    return head, report


def head_scores(head: DepthHead, features: torch.Tensor) -> torch.Tensor:
    """[N, K - k_min] continue-scores of pooled features (what the engine computes from the same rows)."""
    return torch.sigmoid(features.float() @ head.weight.t() + head.bias)


# -------------------------------------------------------------------------- export
def export_checkpoint(model_dir: str, head_path: str, out_dir: str) -> str:
    """A new checkpoint directory that carries the head: every file of ``model_dir`` linked (``config.json`` and a
    weight index rewritten), ``loop_config.depth_head`` declared, the head in ``depth_head.safetensors`` (with its
    configuration in the metadata, as a head file). ``out_dir`` must not exist or be empty: links of an earlier
    export into it would stay (another model's weights under this head). Written beside it and renamed into place
    when complete; the links are absolute (copy with ``cp -rL`` to move or publish the directory)."""
    cfg, tensors = read_head_file(head_path)
    model_dir, out_dir = os.path.abspath(model_dir), os.path.abspath(out_dir)
    if os.path.realpath(out_dir) == os.path.realpath(model_dir):
        raise ValueError(f"{out_dir} is the source checkpoint itself: export into a new directory")
    if os.path.lexists(out_dir) and (not os.path.isdir(out_dir) or os.listdir(out_dir)):
        raise ValueError(f"{out_dir} exists and is not an empty directory: export into a new one (an earlier "
                         "export's links would stay)")
    if PREFIX + "weight" not in tensors:
        raise ValueError(f"{head_path}: no {PREFIX}weight tensor")
    head = DepthHead(cfg, tensors[PREFIX + "weight"].shape[-1] // 2)
    head.load_tensors(tensors)  # (its tensor names and shapes against its configuration)
    with open(os.path.join(model_dir, "config.json")) as f:
        config = json.load(f)
    if config.get("hidden_size") and int(config["hidden_size"]) != head.hidden_size:
        raise ValueError(f"{head_path} reads 2 x {head.hidden_size} features, {model_dir} has hidden size "
                         f"{config['hidden_size']} (a head trained for another model?)")
    lc = dict(config.get("loop_config") or {})
    lc["depth_head"] = cfg.to_dict()
    config["loop_config"] = lc
    index = os.path.join(model_dir, "model.safetensors.index.json")
    os.makedirs(os.path.dirname(out_dir), exist_ok=True)
    tmp = staging_dir(os.path.dirname(out_dir), os.path.basename(out_dir))
    try:
        for fn in sorted(os.listdir(model_dir)):
            if fn not in ("config.json", "model.safetensors.index.json", HEAD_FILE):
                os.symlink(os.path.join(model_dir, fn), os.path.join(tmp, fn))
        with open(os.path.join(tmp, "config.json"), "w") as f:
            json.dump(config, f, indent=2)
        save_head_file(os.path.join(tmp, HEAD_FILE), head)
        if os.path.exists(index):
            with open(index) as f:
                idx = json.load(f)
            idx["weight_map"].update({k: HEAD_FILE for k in tensors})
            lost = sorted({fn for fn in idx["weight_map"].values() if not os.path.isfile(os.path.join(tmp, fn))})
            if lost:
                raise FileNotFoundError(f"{index} maps tensors to files {model_dir} does not have: {lost[:3]}")
            with open(os.path.join(tmp, "model.safetensors.index.json"), "w") as f:
                json.dump(idx, f, indent=1)
        os.replace(tmp, out_dir)  # (out_dir: absent or an empty directory)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return out_dir


# ----------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m simpleloop.train.depth_head", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table", help="the (example x depth) loss table, features and readouts")
    t.add_argument("--model", required=True)
    t.add_argument("--data", required=True, help="JSON lines: prompt, continuation (text or ids), source")
    t.add_argument("--out", required=True)
    t.add_argument("--max-loops", type=int, default=None, help="K (default: the checkpoint's trained maximum)")
    t.add_argument("--window", type=int, default=16384,
                   help="decision window: the engine's chunked_prefill_size (recorded in the fitted head)")
    t.add_argument("--tokens-per-batch", type=int, default=32768)
    t.add_argument("--max-cont", type=int, default=512, help="continuation tokens scored at most")
    t.add_argument("--limit", type=int, default=None)
    t.add_argument("--attention", default="auto")
    t.add_argument("--allow-untrained-loop-config", action="store_true")
    f = sub.add_parser("fit", help="fit the head on a table")
    f.add_argument("--table", required=True)
    f.add_argument("--out", required=True, help="depth_head.safetensors to write")
    f.add_argument("--k-min", type=int, default=1, help="the shallowest depth the head may choose")
    f.add_argument("--max-loops", type=int, default=None, help="the deepest depth the head may choose (default: the table's)")
    f.add_argument("--delta", type=float, default=0.02)
    f.add_argument("--tau", type=float, default=0.5)
    f.add_argument("--val-frac", type=float, default=0.15)
    f.add_argument("--sources", default=None, help="comma-separated sources to train on (default: all)")
    f.add_argument("--l2", default="0.001,0.01,0.1,1,10", help="L2 penalties to choose from on the held-out split")
    f.add_argument("--no-class-weights", action="store_true",
                   help="plain BCE: scores are the probability that a deeper depth helps (default: classes weigh the same)")
    e = sub.add_parser("export", help="a checkpoint directory carrying the head")
    e.add_argument("--model", required=True)
    e.add_argument("--head", required=True)
    e.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.cmd == "table":
        from simpleloop.utils.tokenizer import load_tokenizer

        tok = load_tokenizer(args.model)
        examples = load_examples(args.data, tok, args.limit)
        table = build_table(args.model, examples, max_loops=args.max_loops, window=args.window,
                            tokens_per_batch=args.tokens_per_batch, max_cont=args.max_cont, attention=args.attention,
                            allow_untrained=args.allow_untrained_loop_config)
        torch.save(table, args.out)
        L = table["losses"]
        print(json.dumps({"examples": len(examples), "mean_loss_per_depth": [round(float(x), 4) for x in L.mean(0)]}))
    elif args.cmd == "fit":
        table = torch.load(args.table, weights_only=False)
        mask = None
        if args.sources:
            keep = set(args.sources.split(","))
            mask = torch.tensor([s in keep for s in table["sources"]])
        head, report = fit_head(table, k_min=args.k_min, delta=args.delta, tau=args.tau, val_frac=args.val_frac,
                                train_mask=mask, l2_grid=[float(x) for x in args.l2.split(",")],
                                class_weights=not args.no_class_weights, max_loops=args.max_loops)
        report["table"] = os.path.basename(args.table)  # (the head file may leave this machine: no local path)
        save_head_file(args.out, head, extra=report)
        print(json.dumps(report, indent=1))
    else:
        print(export_checkpoint(args.model, args.head, args.out))


if __name__ == "__main__":
    main()
