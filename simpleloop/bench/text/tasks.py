"""The text accuracy tasks: few-shot evals of a (looped) base model through an engine, at given depths.

* GSM8K (8-shot, greedy generation, exact match of the final number)
* MMLU (5-shot from the subject's dev split, a seeded subset; the answer letter's log-probability at the last
  prompt token)
* HellaSwag and ARC-Challenge (zero-shot; the length-normalized log-likelihood of each ending, acc_norm)

``engine`` is anything with ``Engine.generate``'s interface (``generate(prompts, sampling_params)`` returning
``{"text", "meta_info": {"completion_tokens"}}`` per prompt) and a ``tokenizer``; ``scorer`` gives
log-likelihoods (``continuation_logprobs`` / ``last_logprobs``): ``engines.ours.Scorer`` runs the engine's own
prefill forwards (batched, the serving kernels, each request at the depth evaluated), the baselines' adapters
their prompt log-probabilities. A task returns its metric (``acc`` / ``acc_norm``), ``n`` and, for paired
comparisons (``compare.py``), ``items``: each item's correctness as a string of 0 / 1 in the data's order, and
``items_digest``: a digest of the scored items themselves, in that order.

A scored continuation is split from its context as lm-evaluation-harness splits it (``continuation_pair``): the
two texts are encoded as one, without the special tokens a tokenizer adds by itself, and the continuation is what
follows the context's own encoding.

Data: the public Hugging Face datasets as parquet files under ``--data-dir`` (``openai/gsm8k`` main,
``cais/mmlu`` all, ``Rowan/hellaswag``, ``allenai/ai2_arc`` ARC-Challenge), found by their path names.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time

__all__ = ["gsm8k", "mmlu", "multiple_choice", "hellaswag", "arc", "_parquet", "_find", "RUNS", "continuation_pair",
           "letter_ids", "items_digest"]


def _parquet(paths):
    """The rows of a parquet file, or of a split's shards (a list, read in order)."""
    import pyarrow.parquet as pq

    rows = []
    for p in [paths] if isinstance(paths, str) else paths:
        rows.extend(pq.read_table(p).to_pylist())
    return rows


def _find(d, dataset, configs, split):
    """The parquet shards of one split of a Hugging Face dataset under ``d``: ``<split>-*.parquet`` (or
    ``<split>.parquet``) in a directory named after one of ``configs``, or every ``*.parquet`` in
    ``<config>/<split>/`` (the Hub's converted-parquet layout), below a directory whose name ends in
    ``dataset`` (``openai__gsm8k``, ``datasets--openai--gsm8k``, ``gsm8k``) or in ``d`` itself when its
    name does. Only the path below ``d`` is matched (a ``train`` in ``d``'s own path selects nothing), and
    copies in two directories are refused: which one was read would depend on the listing order."""
    configs = (configs,) if isinstance(configs, str) else tuple(configs)
    named = re.compile(rf"(^|[-_]){re.escape(dataset)}$")
    shard = re.compile(rf"{re.escape(split)}(-.*)?\.parquet")
    d = os.path.abspath(d)
    here = bool(named.search(os.path.basename(d)))
    found: dict[str, list[str]] = {}
    for root, dirs, files in os.walk(d, followlinks=True):
        dirs.sort()
        rel = os.path.relpath(root, d)
        parts = [] if rel == "." else rel.split(os.sep)
        for f in files:
            if not f.endswith(".parquet"):
                continue
            if parts and parts[-1] in configs and shard.fullmatch(f):
                above = parts[:-1]
            elif len(parts) >= 2 and parts[-2] in configs and parts[-1] == split:
                above = parts[:-2]
            else:
                continue
            if here or any(named.search(p) for p in above):
                found.setdefault(root, []).append(os.path.join(root, f))
    if not found:
        raise FileNotFoundError(f"{dataset} ({'/'.join(configs)}) {split}: no {split}-*.parquet under {d}")
    if len(found) > 1:
        raise ValueError(f"{dataset} {split}: copies in {', '.join(sorted(found))}: give a --data-dir that holds one")
    return sorted(next(iter(found.values())))


def items_digest(items) -> str:
    """16 hex digits of SHA-256 over the scored items in order (each one's question, choices and reference): two
    results with the same digest scored the same items in the same order, which a paired comparison needs
    (``compare.py``; equal counts, splits and seeds do not show that)."""
    h = hashlib.sha256()
    for it in items:
        h.update(json.dumps(it, sort_keys=True, ensure_ascii=False, default=str).encode() + b"\n")
    return h.hexdigest()[:16]


def _encode(tok, text: str) -> list[int]:
    """``text``'s token ids without the special tokens a tokenizer adds by itself (a BOS, an EOS). The SentencePiece
    fallback (``utils/tokenizer.py``) adds none and takes no such argument."""
    try:
        return list(tok.encode(text, add_special_tokens=False))
    except TypeError as e:
        if "add_special_tokens" not in str(e):
            raise
        return list(tok.encode(text))


def continuation_pair(tok, context: str, continuation: str) -> tuple[list[int], list[int]]:
    """(context ids, continuation ids) of a scored continuation, split as lm-evaluation-harness splits them: the
    context's trailing whitespace moves to the continuation, context + continuation is encoded as one text, and the
    continuation is the part after the context's own encoding, with no special token added to either. Encoded on
    its own, a continuation can start with tokens that are not its own: a tokenizer's BOS (Nanbeige's
    ``<|im_start|>``) or a SentencePiece word-start piece ("▁" before "▁the"). Where a token merges across the
    boundary, the two encodings part before the context ends; the whole text's tokens from there on are scored,
    so the model reads exactly the whole text's tokens either way."""
    n = len(context) - len(context.rstrip())
    if n:
        context, continuation = context[:-n], context[-n:] + continuation
    whole = _encode(tok, context + continuation)
    ctx = _encode(tok, context)
    k = 0
    while k < min(len(ctx), len(whole)) and ctx[k] == whole[k]:
        k += 1
    if k == 0 or k == len(whole):
        raise ValueError(f"cannot score {continuation!r} after {context[-40:]!r}: the context or the continuation "
                         "has no token of its own")
    return whole[:k], whole[k:]


def letter_ids(tok, prompt: str, letters: str = "ABCD") -> list[int]:
    """The token ids of the answer letters as continuations of ``prompt`` (" A", " B", ...). MMLU reads one
    next-token distribution at the prompt's last token, so every letter must be exactly one token, and a different
    one; a tokenizer for which that does not hold is refused (a letter split in two, or merged with the prompt's
    last token, would score another event)."""
    ids = []
    whole = _encode(tok, prompt)
    for c in letters:
        ctx, cont = continuation_pair(tok, prompt, f" {c}")
        if ctx != whole or len(cont) != 1:
            raise ValueError(f"MMLU scores one token per answer letter after the prompt's last token, but {c!r} there "
                             f"is {len(cont)} tokens ({cont}) after {len(ctx)} of the prompt's {len(whole)} tokens "
                             "with this tokenizer")
        ids.append(cont[0])
    if len(set(ids)) != len(ids):
        raise ValueError(f"MMLU needs a different token per answer letter, got {dict(zip(letters, ids))}")
    return ids


def gsm8k(engine, data_dir, depth, n=None, shots=8, split="test"):
    """``split="train"``: the training problems after the few-shot ones (7465 more items, for a tighter paired
    comparison of two checkpoints whose training data did not contain them)."""
    train = _parquet(_find(data_dir, "gsm8k", "main", "train"))
    test = (train[shots:] if split == "train" else _parquet(_find(data_dir, "gsm8k", "main", "test")))[: n or None]
    fewshot = "".join(f"Question: {x['question']}\nAnswer: {x['answer']}\n\n" for x in train[:shots])
    prompts = [fewshot + f"Question: {x['question']}\nAnswer:" for x in test]
    # (no stop strings in SamplingParams: the answer is cut at the next "Question:" afterwards)
    sp = {"max_new_tokens": 256, "temperature": 0.0, "num_loops": depth}
    t = time.time()
    outs = engine.generate(prompts, sp)
    dt = time.time() - t
    items = []
    for x, o in zip(test, outs):
        gold = x["answer"].split("####")[-1].strip().replace(",", "")
        text = o["text"].split("\n\nQuestion:")[0]
        m = re.search(r"####\s*(-?[\d,\.]+)", text)
        nums = [m.group(1)] if m else re.findall(r"-?\d[\d,]*\.?\d*", text)
        pred = nums[-1].replace(",", "").rstrip(".") if nums else None
        items.append(int(pred is not None and pred == gold))
    toks = sum(o["meta_info"]["completion_tokens"] for o in outs)
    return {"acc": sum(items) / len(test), "n": len(test), "split": split, "gen_seconds": dt, "gen_tokens": toks,
            "items": "".join(map(str, items)), "items_digest": items_digest((x["question"], x["answer"]) for x in test)}


def mmlu(engine, scorer, data_dir, depth, n=2000, shots=5, seed=0):
    dev = _parquet(_find(data_dir, "mmlu", "all", "dev"))
    test = _parquet(_find(data_dir, "mmlu", "all", "test"))
    random.Random(seed).shuffle(test)
    test = test[:n]
    by_subject = {}
    for x in dev:
        by_subject.setdefault(x["subject"], []).append(x)
    L = "ABCD"

    def fmt(x, ans=True):
        s = x["question"].strip() + "\n" + "".join(f"{L[i]}. {c}\n" for i, c in enumerate(x["choices"])) + "Answer:"
        return s + (f" {L[x['answer']]}\n\n" if ans else "")

    tok = engine.tokenizer
    texts = []
    for x in test:
        head = f"The following are multiple choice questions (with answers) about {x['subject'].replace('_', ' ')}.\n\n"
        texts.append(head + "".join(fmt(d) for d in by_subject[x["subject"]][:shots]) + fmt(x, False))
    prompts = [tok.encode(t) for t in texts]
    # every prompt ends in "Answer:", so the letters' tokens after it are those after any one prompt; and the
    # prompt's own last token must be the text's (a tokenizer that appends an EOS would score after that)
    cands = letter_ids(tok, texts[0], L)
    plain = _encode(tok, texts[0])
    if prompts[0][len(prompts[0]) - len(plain):] != plain:
        raise ValueError("MMLU scores at the prompt's last token, but this tokenizer appends tokens to the text")
    lp = scorer.last_logprobs(prompts, depth, cands)
    items = [int(max(range(4), key=lambda i: s[i]) == x["answer"]) for s, x in zip(lp, test)]
    return {"acc": sum(items) / len(test), "n": len(test), "shots": shots, "seed": seed,
            "items": "".join(map(str, items)),
            "items_digest": items_digest((x["subject"], x["question"], list(x["choices"]), x["answer"]) for x in test)}


def multiple_choice(engine, scorer, depth, items):
    """items: [(context text, [ending texts], gold index)] -> acc_norm (log-likelihood / ending bytes). Each
    ending is scored as the continuation of its context (``continuation_pair``)."""
    tok = engine.tokenizer
    pairs = [continuation_pair(tok, ctx, e) for ctx, ends, _ in items for e in ends]
    lls = scorer.continuation_logprobs(pairs, depth)
    best = {}
    k = 0
    for qi, (ctx, ends, gold) in enumerate(items):
        scores = [lls[k + j] / max(len(e.encode()), 1) for j, e in enumerate(ends)]
        best[qi] = max(range(len(ends)), key=lambda j: scores[j]) == gold
        k += len(ends)
    return {"acc_norm": sum(best.values()) / len(items), "n": len(items),
            "items": "".join(str(int(best[q])) for q in range(len(items))),
            "items_digest": items_digest((ctx, list(ends), gold) for ctx, ends, gold in items)}


def hellaswag(engine, scorer, data_dir, depth, n=2000):
    rows = _parquet(_find(data_dir, "hellaswag", ("data", "default"), "validation"))[:n]

    def clean(t):
        return re.sub(r"\[.*?\]", "", t.replace(" [title]", ". ")).replace("  ", " ").strip()

    items = [(clean(r["activity_label"] + ": " + r["ctx_a"] + " " + r["ctx_b"].capitalize()),
              [" " + clean(e) for e in r["endings"]], int(r["label"])) for r in rows]
    return multiple_choice(engine, scorer, depth, items)


def arc(engine, scorer, data_dir, depth):
    rows = _parquet(_find(data_dir, "ai2_arc", "ARC-Challenge", "test"))
    items = []
    for r in rows:
        labels = list(r["choices"]["label"])
        if r["answerKey"] not in labels:
            continue
        items.append((f"Question: {r['question']}\nAnswer:", [" " + t for t in r["choices"]["text"]], labels.index(r["answerKey"])))
    return multiple_choice(engine, scorer, depth, items)


# the runner's call of each task: (adapter, depth, the runner's arguments) -> result
RUNS = {
    "gsm8k": lambda ev, d, a: gsm8k(ev, a.data_dir, d, a.gsm8k_n or None, split=a.gsm8k_split),
    "mmlu": lambda ev, d, a: mmlu(ev, ev.scorer, a.data_dir, d, a.mmlu_n),
    "hellaswag": lambda ev, d, a: hellaswag(ev, ev.scorer, a.data_dir, d, a.hellaswag_n),
    "arc": lambda ev, d, a: arc(ev, ev.scorer, a.data_dir, d),
}
