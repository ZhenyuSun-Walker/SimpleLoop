"""Paired comparison of two accuracy results with per-item correctness (an arm against its twin): ``--out`` files of
``python -m simpleloop.bench text accuracy --per-item`` (``scripts/eval_loop_lm.py``) or their ``--json-out`` records.

For every task and every depth of ``A`` it compares A at that depth with B at ``--b-depth`` (default: B's only
or first depth) item by item: the accuracy difference, its paired standard error ``sd(a_i - b_i) / sqrt(n)``
(the items are shared, so this is much smaller than the two accuracies' own errors), the discordant counts
(A right / B wrong, and the reverse) and the exact two-sided McNemar p-value.

    python -m simpleloop.bench compare arm.json twin.json [--b-depth 1] [--json out.json]
    (python scripts/compare_evals.py takes the same arguments)

Two results are paired only when they scored the same items in the same order: their ``items_digest`` (a digest
of the scored items, written since the field exists) must be equal; results without one must agree on the count,
split, seed and shots, and the table says the items were not verified. A file of records is read as one run of one
model on one engine: ``--a-model`` / ``--b-model`` and ``--a-engine`` / ``--b-engine`` pick one where a file holds
several, and two records of one task and depth are refused (a later run would replace an earlier one unseen).
Multimodal accuracy records (no depth) are not paired here.
"""

from __future__ import annotations

import argparse
import json
import math

__all__ = ["paired", "compare", "load", "SAME_ITEMS", "_binom_two_sided", "main"]

UNVERIFIED = "items not verified (a result without items_digest)"


def _binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided sign-test p-value for k successes of n at p = 1/2."""
    if n == 0:
        return 1.0
    k = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired(a: str, b: str) -> dict:
    """a, b: per-item correctness strings of equal length."""
    if len(a) != len(b):
        raise ValueError(f"item counts differ: {len(a)} vs {len(b)}")
    n = len(a)
    xa = [int(c) for c in a]
    xb = [int(c) for c in b]
    d = [x - y for x, y in zip(xa, xb)]
    mean = sum(d) / n
    var = sum((x - mean) ** 2 for x in d) / max(n - 1, 1)
    se = math.sqrt(var / n)
    a_only = sum(1 for x, y in zip(xa, xb) if x and not y)
    b_only = sum(1 for x, y in zip(xa, xb) if y and not x)
    return {"n": n, "acc_a": sum(xa) / n, "acc_b": sum(xb) / n, "diff": mean, "se": se,
            "a_only": a_only, "b_only": b_only, "p_mcnemar": _binom_two_sided(a_only, a_only + b_only)}


# what selects a task's items besides their count: results that differ in one hold other items
SAME_ITEMS = ("split", "seed", "shots")


def compare(ra: dict, rb: dict, b_depth: str | None = None) -> dict:
    bd = str(b_depth) if b_depth is not None else sorted(rb["depths"], key=_depth_key)[0]
    if bd not in rb["depths"]:
        raise ValueError(f"B has no depth {bd} (has: {', '.join(sorted(rb['depths'], key=_depth_key))})")
    out = {}
    for da, tasks in sorted(ra["depths"].items(), key=lambda kv: _depth_key(kv[0])):
        for task, r in tasks.items():
            if not isinstance(r, dict) or "items" not in r:
                continue
            other = rb["depths"][bd].get(task)
            if not other or "items" not in other:
                continue
            dig_a, dig_b = r.get("items_digest"), other.get("items_digest")
            if dig_a and dig_b:
                if dig_a != dig_b:
                    raise ValueError(f"{task}: A and B scored different items (items_digest {dig_a} vs {dig_b}): "
                                     "no paired comparison")
            else:  # (results written before the digest: what selects the items besides their count)
                for k in SAME_ITEMS:
                    if r.get(k) != other.get(k):
                        raise ValueError(f"{task}: A and B scored different items ({k} {r.get(k)!r} vs "
                                         f"{other.get(k)!r}): no paired comparison")
            out[f"{task}@d{da}"] = paired(r["items"], other["items"])
            if not (dig_a and dig_b):
                out[f"{task}@d{da}"]["note"] = UNVERIFIED
    return out


def load(path: str, model: str | None = None, engine: str | None = None) -> dict:
    """A result file as ``{"model", "depths": {depth: {task key: result}}}``: an ``--out`` file as it is, a file of
    accuracy records (JSON lines, ``schema.py``) grouped by depth. The records must be of one model and one engine
    (``model`` / ``engine`` pick them where the file holds several) with one record per task and depth."""
    with open(path) as f:
        text = f.read()
    try:
        res = json.loads(text)
    except ValueError:
        res = None
    if isinstance(res, dict) and "depths" in res:
        return res
    recs = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get("kind") != "accuracy" or "result_key" not in r:
            continue
        if "depth" not in r:
            raise ValueError(f"{path}: a {r.get('track', '?')} accuracy record of {r.get('task')!r} has no depth: "
                             "only text accuracy results are paired")
        recs.append(r)
    picked = [r for r in recs if model in (None, r.get("model")) and engine in (None, r.get("engine"))]
    runs = sorted({(str(r.get("model")), str(r.get("engine"))) for r in picked})
    if len(runs) > 1:
        names = ", ".join(f"{m} on {e}" for m, e in runs)
        raise ValueError(f"{path} holds results of several models or engines ({names}): pick one with "
                         "--a-model / --b-model, --a-engine / --b-engine")
    out: dict = {"model": picked[0].get("model") if picked else None, "depths": {}}
    for r in picked:
        d = str(r["depth"])
        if r["result_key"] in out["depths"].get(d, {}):
            raise ValueError(f"{path}: two records of {r['result_key']} at depth {d} (several runs in one file): "
                             "keep the run to compare in a file of its own")
        out["depths"].setdefault(d, {})[r["result_key"]] = r
    if not out["depths"]:
        raise ValueError(f"{path}: no accuracy results" + (" of the selected model / engine" if recs else ""))
    return out


def _depth_key(d):
    return (0, int(d)) if str(d).lstrip("-").isdigit() else (1, str(d))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--b-depth", default=None)
    ap.add_argument("--json", default=None)
    for side in ("a", "b"):
        ap.add_argument(f"--{side}-model", default=None, help=f"records of {side.upper()}: this model's only")
        ap.add_argument(f"--{side}-engine", default=None, help=f"records of {side.upper()}: this engine's only")
    args = ap.parse_args(argv)
    try:
        ra, rb = load(args.a, args.a_model, args.a_engine), load(args.b, args.b_model, args.b_engine)
        res = compare(ra, rb, args.b_depth)
    except ValueError as e:
        ap.error(str(e))
    print(f"A = {ra['model']}\nB = {rb['model']}")
    print(f"{'task@depth':24s} {'n':>6s} {'A':>7s} {'B':>7s} {'A-B':>7s} {'se':>6s} {'A only':>7s} {'B only':>7s} {'p':>7s}")
    for k, r in res.items():
        print(f"{k:24s} {r['n']:6d} {100 * r['acc_a']:7.2f} {100 * r['acc_b']:7.2f} {100 * r['diff']:+7.2f} "
              f"{100 * r['se']:6.2f} {r['a_only']:7d} {r['b_only']:7d} {r['p_mcnemar']:7.3f}"
              + (f"  ({r['note']})" if r.get("note") else ""))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
