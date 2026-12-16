"""Multimodal accuracy: public image benchmarks through an engine (chat prompts with images, greedy).

    python -m simpleloop.bench multimodal accuracy MODEL --data-dir $DATA/bench --tasks mmmu [--engine vllm]
        [--limit 100] [--max-images 1] [--max-new-tokens 8192] [--chat-kwargs '{"reasoning_effort": "none"}']

Every item is one user turn through the checkpoint's chat template: its images first (one image part each),
then the task's prompt (``multimodal/tasks.py``); both engines get the same token prompt and the same image
files (ours: the encoded bytes, which the engine decodes as a server does; vLLM: PIL images of the same bytes,
which its processor converts). Greedy decoding up to ``--max-new-tokens`` or the end-of-turn token; the final
answer (after any thinking) is scored by the task's rule. Datasets: ``python -m simpleloop.bench data prepare``.

``--limit N`` takes a seeded random subset of N items (``--seed``), the same for every engine; ``--max-images``
keeps the items with at most that many images (MMMU validation: 857 of 900 items have one). ``--items-out``
appends every item's output and verdict (JSON lines); ``--json-out`` one result record (``schema.py``) per task.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

from .. import registry, schema
from ..common import OURS
from ..engines import module
from ..workloads import PLACEHOLDER, chat_ids
from .data import load_items
from .tasks import final_answer

SUITE = dict(track="multimodal", kind="accuracy", suite="tasks")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--data-dir", required=True, help="the prepared datasets' root (data prepare --out)")
    p.add_argument("--tasks", default="mmmu")
    p.add_argument("--engine", default=OURS, choices=[OURS, "vllm"])
    p.add_argument("--limit", type=int, default=0, help="a seeded random subset of this many items (0: all)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-images", type=int, default=1, help="keep items with at most this many images")
    p.add_argument("--max-new-tokens", type=int, default=8192)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--chat-kwargs", default="{}",
                   help="JSON passed to the chat template, e.g. '{\"reasoning_effort\": \"none\"}' (Inkling 2)")
    p.add_argument("--max-running", type=int, default=256)
    p.add_argument("--max-model-len", type=int, default=32768, help="vllm: the context window")
    p.add_argument("--mem-fraction", type=float, default=0.85, help="vllm: gpu_memory_utilization")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="simpleloop: any other ServerArgs field (repeatable)")
    p.add_argument("--json-out", default=None, help="append one result record per task (JSON lines)")
    p.add_argument("--items-out", default=None, help="append every item's prompt length, output and verdict (JSON lines)")
    p.add_argument("--per-item", action="store_true", help="keep each item's correctness (a 0 / 1 string) in the records")
    return p


def select(items: list[dict], max_images: int, limit: int, seed: int) -> list[dict]:
    """Items with 1..max_images images; with ``limit``, a seeded random subset of that many, in the data's order."""
    keep = [it for it in items if 1 <= len(it["image_paths"]) <= max_images]
    if limit and limit < len(keep):
        picked = set(random.Random(seed).sample(range(len(keep)), limit))
        keep = [it for i, it in enumerate(keep) if i in picked]
    return keep


def image_token(model: str) -> int:
    """The image placeholder's token id: the processor config's ``image_token`` (Inkling 2: 200054)."""
    from ...utils.tokenizer import load_tokenizer

    path = os.path.join(model, "processor_config.json")
    if os.path.exists(path):
        name = json.load(open(path)).get("image_token")
        if name:
            tid = load_tokenizer(model).convert_tokens_to_ids(name)
            if isinstance(tid, int) and tid >= 0:
                return tid
    return PLACEHOLDER


def main(argv=None) -> None:
    p = parser()
    a = p.parse_args(argv)
    known = registry.tasks("multimodal")
    names = a.tasks.split(",")
    for t in names:
        if t not in known:
            p.error(f"unknown multimodal task {t!r} (have: {', '.join(known)})")
    chat_kwargs = json.loads(a.chat_kwargs)

    from ...utils.tokenizer import load_tokenizer
    from ..text.prompts import eos_ids

    tok = load_tokenizer(a.model)
    placeholder = image_token(a.model)
    work = []
    for name in names:
        task = known[name]
        items = select(load_items(a.data_dir, task.extra["prepared"]), a.max_images, a.limit, a.seed)
        if not items:
            raise SystemExit(f"{name}: no items with 1..{a.max_images} images under {a.data_dir}")
        work.append((task, items))
    t0 = time.perf_counter()
    if a.engine == OURS:
        ev = module(OURS).Accuracy(a.model, max_running=a.max_running, sets=a.set)
    else:
        ev = module(a.engine).Accuracy(a.model, max_running=a.max_running, max_model_len=a.max_model_len,
                                       max_images=a.max_images, mem_fraction=a.mem_fraction,
                                       stop_ids=eos_ids(a.model, tok, []))
        ev.placeholder = placeholder
    model = os.path.basename(a.model.rstrip("/"))
    print(f"== {a.engine}  {model}  init={time.perf_counter() - t0:.0f}s  {ev.info}  chat_kwargs={chat_kwargs}", flush=True)
    for task, items in work:
        impl = registry.resolve(task.run)
        ids = []
        for it in items:
            q = chat_ids(tok, impl.prompt(it), images=len(it["image_paths"]), **chat_kwargs)
            if q.count(placeholder) != len(it["image_paths"]):
                raise SystemExit(f"{it['id']}: the chat template wrote {q.count(placeholder)} image placeholders "
                                 f"for {len(it['image_paths'])} images")
            ids.append(q)
        images = []
        for it in items:
            pics = []
            for path in it["image_paths"]:
                with open(path, "rb") as f:
                    pics.append(f.read())
            images.append(pics)
        sp = {"max_new_tokens": a.max_new_tokens, "temperature": a.temperature}
        t = time.perf_counter()
        outs = ev.generate_ids(ids, [dict(sp) for _ in ids], images=images)
        dt = time.perf_counter() - t
        lens = getattr(ev, "last_prompt_lens", None) or [None] * len(ids)  # (the prompts with their image tokens)
        verdicts = []
        for it, q, out, plen in zip(items, ids, outs, lens):
            text = tok.decode(out)
            answer, finished = final_answer(text)
            v = impl.score(it, answer)
            v.update(finished=finished, answer=answer[:200], output_tokens=len(out))
            verdicts.append(v)
            if a.items_out:
                schema.append(a.items_out, dict(task=task.name, engine=a.engine, model=model, id=it["id"],
                                                prompt_tokens=plen, output_tokens=len(out), correct=v["correct"],
                                                pred=v["pred"], parsed=v["parsed"], finished=finished, output=text))
        n = len(items)
        correct = sum(v["correct"] for v in verdicts)
        prompt_tokens = sum(lens) / n if all(x is not None for x in lens) else None
        groups = {}
        for it, v in zip(items, verdicts):
            g = groups.setdefault(str(it.get(impl.group)), [0, 0])
            g[0] += v["correct"]
            g[1] += 1
        row = dict(engine=a.engine, task=task.name, result_key=task.result_key, metric=task.metric, score=correct / n,
                   n=n, subset=_subset(a, n), correct=correct, no_answer=sum(not v["finished"] for v in verdicts),
                   unparsed=sum(not v["parsed"] for v in verdicts), by=({k: g[0] / g[1] for k, g in sorted(groups.items())}),
                   by_n={k: g[1] for k, g in sorted(groups.items())}, mean_prompt_tokens=prompt_tokens, gen_seconds=round(dt, 1),
                   output_tokens=sum(v["output_tokens"] for v in verdicts),
                   mean_output_tokens=sum(v["output_tokens"] for v in verdicts) / n,
                   max_new_tokens=a.max_new_tokens, chat_kwargs=chat_kwargs)
        row[task.metric] = row["score"]
        for k in sorted({k for v in verdicts for k in v.get("also", {})}):  # a task's secondary metrics
            row[k] = sum(bool(v.get("also", {}).get(k)) for v in verdicts) / n
        if a.per_item:
            row["items"] = "".join(str(int(v["correct"])) for v in verdicts)
        also = "".join(f" {k}={row[k]:.4f}" for k in sorted({k for v in verdicts for k in v.get("also", {})}))
        print(f"EVAL {task.name}: {task.metric}={row['score']:.4f} ({correct}/{n}){also}  no_answer={row['no_answer']} "
              f"unparsed={row['unparsed']}  by {row['by']}  {dt:.0f}s, {row['mean_output_tokens']:.0f} output tokens "
              f"per item", flush=True)
        schema.append(a.json_out, schema.stamp(row, **SUITE, model=model, settings=a))


def _subset(a, n: int) -> str:
    parts = [f"max_images={a.max_images}"]
    if a.limit:
        parts.append(f"limit={a.limit} seed={a.seed}")
    return " ".join(parts) + f" n={n}"


if __name__ == "__main__":
    main()
