"""Text accuracy: quick few-shot evals of a (looped) base model through an engine, at given depths.

* GSM8K (8-shot, greedy generation through ``Engine.generate``, exact match of the final number)
* MMLU (5-shot from the subject's dev split, a seeded subset; the answer letter's logit at the last
  prompt token)
* HellaSwag and ARC-Challenge (zero-shot; the length-normalized log-likelihood of each ending, acc_norm)

Log-likelihoods come from the engine's own prefill forwards (``ModelRunner.forward``, batched, the
serving kernels), each request at the depth being evaluated. The tasks are listed in ``registry.TASKS``
(prompts and scoring rules in ``text/tasks.py``).

    python -m simpleloop.bench text accuracy MODEL --data-dir /data/eval --depths 1,2,3 --out results.json
    (python scripts/eval_loop_lm.py takes the same arguments)

``--per-item`` also records each item's correctness (a string of 0 / 1 in the data's order) per task and depth,
for paired comparisons between two checkpoints (``python -m simpleloop.bench compare``, ``scripts/compare_evals.py``).

``--engine vllm|sglang`` runs the same tasks on a baseline at the checkpoint's default depth: text prompts through
the checkpoint's tokenizer (no remote code), log-likelihoods from the engine's prompt log-probabilities.
``--json-out`` appends one result record (``schema.py``) per task and depth.
"""

from __future__ import annotations

import argparse
import json
import time

from .. import registry, schema
from ..common import OURS
from ..engines import ENGINES, module
from ..engines.ours import Scorer
from .tasks import _find, _parquet, arc, gsm8k, hellaswag, mmlu, multiple_choice

SUITE = dict(track="text", kind="accuracy", suite="tasks")

__all__ = ["Scorer", "gsm8k", "mmlu", "multiple_choice", "hellaswag", "arc", "_parquet", "_find", "parser", "adapter",
           "main", "SUITE"]


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--depths", default=None,
                    help="simpleloop: comma-separated loop depths (default: the checkpoint's default depth)")
    ap.add_argument("--tasks", default="gsm8k,mmlu,hellaswag,arc")
    ap.add_argument("--gsm8k-n", type=int, default=0)
    ap.add_argument("--gsm8k-split", default="test", choices=["test", "train"])
    ap.add_argument("--mmlu-n", type=int, default=2000)
    ap.add_argument("--hellaswag-n", type=int, default=2000)
    ap.add_argument("--out", default=None, help="the results as one JSON file (depths -> tasks -> metrics)")
    ap.add_argument("--per-item", action="store_true", help="keep each item's correctness in the results")
    ap.add_argument("--engine", default=OURS, choices=ENGINES,
                    help="vllm / sglang: a baseline at the checkpoint's default depth")
    ap.add_argument("--json-out", default=None, help="append one result record per task and depth (JSON lines)")
    ap.add_argument("--max-running", type=int, default=256)
    ap.add_argument("--max-model-len", type=int, default=4096, help="vllm: the context window")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="simpleloop: any other ServerArgs field (repeatable)")
    return ap


def adapter(a, depths):
    """The engine's ``Accuracy`` adapter: ``generate`` (``Engine.generate``'s interface), ``tokenizer``, ``scorer``."""
    if a.engine == OURS:
        return module(OURS).Accuracy(a.model, depths=depths, max_running=a.max_running, sets=a.set)
    from .prompts import eos_ids

    from ...utils.tokenizer import load_tokenizer

    stops = eos_ids(a.model, load_tokenizer(a.model), [])
    return module(a.engine).Accuracy(a.model, max_running=a.max_running, max_model_len=a.max_model_len, stop_ids=stops)


def main(argv=None) -> None:
    ap = parser()
    args = ap.parse_args(argv)
    names = args.tasks.split(",")
    known = registry.tasks("text")
    for t in names:
        if t not in known:
            ap.error(f"unknown text task {t!r} (have: {', '.join(known)})")
    if args.engine == OURS:
        depths = _depths(ap, args.depths)
    else:
        if args.depths:
            ap.error("--depths: a baseline runs the checkpoint's default depth only")
        depths = ["default"]
    # (ours: the adapter checks every depth against the checkpoint's trained range and the engine's max_loops by the
    # scheduler's rules for a request, before any task runs: the scoring tasks' forwards do not pass the scheduler)
    ev = adapter(args, depths if args.engine == OURS else None)
    if depths is None:  # the depth the checkpoint runs by default, which a baseline's rows sit on
        depths = [ev.default_depth]
    res = {"model": args.model, "depths": {}}
    if args.engine != OURS:
        res["engine"] = args.engine
    for d in depths:
        r = {}
        t0 = time.time()
        depth = d if args.engine == OURS else None
        for name in [n for n in known if n in names]:  # in the registry's order (that of earlier result files)
            task = known[name]
            r[task.result_key] = registry.resolve(task.run)(ev, depth, args)
            if name == "gsm8k":
                print(f"EVAL depth {d} gsm8k: " + json.dumps({k: v for k, v in r[task.result_key].items() if k != "items"}),
                      flush=True)
        r["seconds"] = time.time() - t0
        res["depths"][d] = r
        printed = {k: {kk: vv for kk, vv in v.items() if kk != "items"} if isinstance(v, dict) else v for k, v in r.items()}
        records = [_record(args, ev, known[n], d, r[known[n].result_key]) for n in known if n in names]
        if not args.per_item:
            r = res["depths"][d] = printed
        if args.out:  # (after every depth: a later failure keeps what is done)
            with open(args.out, "w") as f:
                json.dump(res, f, indent=1)
        schema.append(args.json_out, records)
        print(f"EVAL depth {d}: " + json.dumps(printed), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
    print("EVAL done " + json.dumps({"model": args.model, "depths": sorted(res["depths"])}), flush=True)


def _depths(ap, text: str | None) -> list[int] | None:
    """``--depths`` as integers >= 1 (None: not given). Depth 0 is refused: a generation request reads it as the
    default depth, a scoring forward as no loop at all, and both would be recorded as 0."""
    if text is None:
        return None
    try:
        depths = [int(x) for x in text.split(",")]
    except ValueError:
        ap.error(f"--depths: comma-separated integers, got {text!r}")
    if any(d < 1 for d in depths):
        ap.error(f"--depths: loop depths are at least 1, got {text!r}")
    return depths


def _record(a, ev, task, depth, result: dict) -> dict:
    row = dict(engine=a.engine, task=task.name, result_key=task.result_key, depth=depth,
               default_depth=getattr(ev, "default_depth", None), metric=task.metric, score=result.get(task.metric))
    row.update({k: v for k, v in result.items() if k != "items" or a.per_item})
    return schema.stamp(row, **SUITE, model=a.model, settings=a)


if __name__ == "__main__":
    main()
