"""Code generation tasks: HumanEval(+) and MBPP(+) as evalplus evaluates a base model (``evalplus.evaluate`` with
``--greedy --force-base-prompt``; evalplus 0.3.1, HumanEval+ v0.1.10, MBPP+ v0.2.0). The solutions are generated
through the engine and scored by evalplus itself:

* ``humaneval`` / ``mbpp``: the task's ``prompt`` stripped, plus "\\n" (HumanEval: the function's signature and
  docstring; MBPP+: a docstring with the problem and one of its asserts), greedy, at most 768 new tokens
  (evalplus's ``max_new_tokens``); the text decoded without special tokens, cut at the first of evalplus's stop
  strings for a direct completion (``EOS`` and the dataset's ``EXTRA_EOS``), tabs replaced by four spaces. The
  solution is the prompt and the completion.
* ``humaneval_chat`` / ``mbpp_chat``: evalplus's prompt for a model with a chat template (its default without
  ``--force-base-prompt``): an instruction and the task in a user turn, and the assistant turn opened up to
  "```python\\n" (``chat_prompt``); cut at "\\n```\\n" too. The solution is the completion.
* Scoring: evalplus's sanitizer (the imports and the definitions the entry point reaches, from the longest part of
  the text that parses), then ``evalplus.evaluate``: every solution runs in a process of its own under evalplus's
  reliability guard (4 GiB of memory, destructive os calls disabled), each test with a time limit of
  max(1 s, 4 x the reference solution's time on the same machine). ``pass@1``: the tasks whose solution passes
  the original tests (HumanEval, MBPP); ``pass@1_plus``: the original and evalplus's tests (HumanEval+, MBPP+).

evalplus runs in an interpreter of its own (``--evalplus PYTHON``: a virtual environment with
``pip install evalplus``), offline: its dataset files come from ``--data-dir`` (``HumanEvalPlus-v0.1.10.jsonl``
and ``MbppPlus-v0.2.0.jsonl``, as evalplus caches them, or the releases' ``.jsonl.gz``), the files the prompts are
built from. The generated code is executed: run these tasks on a compute node, not on a shared machine.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import subprocess
import time

from .tasks import items_digest

__all__ = ["EOS", "EXTRA_EOS", "CHAT_EOS", "MAX_NEW_TOKENS", "prompt", "chat_prompt", "cut", "evalplus_file",
           "evalplus_task", "run_evalplus", "RUNS"]

# evalplus provider/utility.py (EOS, extra_eos_for_direct_completion, make_raw_chat_prompt), provider/base.py
# (max_new_tokens), codegen.py (the instruct prompt's prefixes); evalplus's file names of each dataset
EOS = ("<|endoftext|>", "<|endofmask|>", "</s>", "\nif __name__", "\ndef main(", "\nprint(")
EXTRA_EOS = {"humaneval": ("\ndef ", "\nclass ", "\nimport ", "\nfrom ", "\nassert "), "mbpp": ('\n"""', "\nassert")}
CHAT_EOS = ("\n```\n",)
MAX_NEW_TOKENS = 768
INSTRUCTION = ("Please provide a self-contained Python script that solves the following problem in a markdown code "
               "block:")
RESPONSE = ("Below is a Python script with a self-contained function that solves the problem and passes corresponding "
            "tests:")
_SPLIT = "-[[]]-this-is-really-our-highest-priority-[[]]-"
DATA = {"humaneval": "HumanEvalPlus", "mbpp": "MbppPlus"}
_OVERRIDE = {"humaneval": "HUMANEVAL_OVERRIDE_PATH", "mbpp": "MBPP_OVERRIDE_PATH"}


def evalplus_file(data_dir: str, dataset: str) -> str:
    """The evalplus dataset file of ``dataset`` (humaneval | mbpp) under ``data_dir``: ``HumanEvalPlus[-v...].jsonl``
    (or ``.jsonl.gz``; not the Mini / NoExtreme sets). Two copies are refused: which one was read would depend on
    the listing order."""
    rx = re.compile(rf"{DATA[dataset]}(-v[0-9.]+)?\.jsonl(\.gz)?")
    found = sorted(os.path.join(root, f) for root, _, files in os.walk(data_dir, followlinks=True)
                   for f in files if rx.fullmatch(f))
    if not found:
        raise FileNotFoundError(f"{dataset}: no {DATA[dataset]}[-vX.Y.Z].jsonl[.gz] under {data_dir}")
    if len(found) > 1:
        raise ValueError(f"{dataset}: copies in {', '.join(found)}: give a --data-dir that holds one")
    return found[0]


def _load(path: str) -> list[dict]:
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        return [json.loads(line) for line in f if line.strip()]


def chat_prompt(tok, task_prompt: str) -> str:
    """evalplus ``make_raw_chat_prompt``: the instruction and the task in a user turn, and the assistant turn of the
    chat template up to the opened code block."""
    user = f"{INSTRUCTION}\n```\n{task_prompt.strip()}\n```\n"
    reply = f"{RESPONSE}\n```python\n{_SPLIT}\n```\n"
    text = tok.apply_chat_template([{"role": "user", "content": user}, {"role": "assistant", "content": reply}],
                                   tokenize=False)
    return text.split(_SPLIT)[0]


def prompt(task: dict, tok=None, chat: bool = False) -> str:
    """The text the model continues: evalplus codegen's ``task["prompt"].strip() + "\\n"``, in the chat prompt when
    ``chat``."""
    p = task["prompt"].strip() + "\n"
    return chat_prompt(tok, p) if chat else p


def cut(text: str, stops) -> str:
    """The text before the first of the stop strings, tabs as four spaces (evalplus's post-processing)."""
    end = min((text.index(s) for s in stops if s in text), default=len(text))
    return text[:end].replace("\t", "    ")


def _text(tok, out: dict) -> str:
    """An output's text without special tokens, as vLLM's (and evalplus's HF backend's) decoding gives it."""
    try:
        return tok.decode(out["output_ids"], skip_special_tokens=True)
    except (TypeError, KeyError, AttributeError):
        return out["text"]


# run by the evalplus interpreter: argv = dataset, raw solutions, sanitized solutions, worker processes
_SCRIPT = r"""
import json, sys
from evalplus.evaluate import evaluate
from evalplus.sanitize import sanitize
dataset, raw, samples, parallel = sys.argv[1:5]
with open(raw) as f, open(samples, "w") as g:
    for line in f:
        r = json.loads(line)
        g.write(json.dumps({"task_id": r["task_id"], "solution": sanitize(r["solution"], entrypoint=r["entry_point"])})
                + "\n")
evaluate(dataset=dataset, samples=samples, parallel=int(parallel))
"""


def run_evalplus(python: str, dataset: str, data_path: str, raw: str, samples: str) -> dict[str, tuple]:
    """Sanitize the solutions of ``raw`` into ``samples`` and test them with ``evalplus.evaluate``, in the
    interpreter ``python``, on the dataset file ``data_path``, one worker process per CPU this process may use.
    Returns {task_id: (base status, plus status)} ("pass", "fail" or "timeout"); evalplus's output goes to
    ``<samples>.log``, its results to ``<samples>_eval_results.json`` (evalplus 0.3; ``.eval_results.json`` from
    0.4)."""
    stem = samples[: -len(".jsonl")]
    names = [stem + "_eval_results.json", stem + ".eval_results.json"]
    for p in names:
        if os.path.exists(p):  # (evalplus would read it back instead of testing)
            os.remove(p)
    env = dict(os.environ, **{_OVERRIDE[dataset]: os.path.abspath(data_path)})
    workers = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    with open(stem + ".log", "w") as log:
        # -I: evalplus's own packages only (not this interpreter's PYTHONPATH)
        rc = subprocess.run([python, "-I", "-c", _SCRIPT, dataset, raw, samples, str(workers)], env=env, stdout=log,
                            stderr=subprocess.STDOUT).returncode
    results = [p for p in names if os.path.exists(p)]
    if rc or not results:
        raise RuntimeError(f"evalplus failed on {samples} (exit {rc}): see {stem}.log")
    with open(results[0]) as f:
        res = json.load(f)["eval"]
    return {tid: (r[0]["base_status"], r[0]["plus_status"]) for tid, r in res.items()}


def evalplus_task(engine, data_dir, depth, dataset: str, evalplus: str, out_dir: str, chat: bool = False,
                  max_new_tokens: int = MAX_NEW_TOKENS, score=None):
    """Generate a greedy solution per task of ``dataset`` (humaneval | mbpp) at ``depth`` and score them with evalplus
    (``score``: ``run_evalplus``, or a function with its interface). The raw solutions, the sanitized ones and
    evalplus's results are written to ``out_dir`` as ``<dataset>[_chat]_d<depth>.*``."""
    path = evalplus_file(data_dir, dataset)
    tasks = _load(path)
    tok = engine.tokenizer
    prompts = [prompt(t, tok, chat) for t in tasks]
    stops = EOS + (CHAT_EOS if chat else EXTRA_EOS[dataset])
    sp = {"max_new_tokens": max_new_tokens, "temperature": 0.0, "num_loops": depth}
    t = time.time()
    outs = engine.generate(prompts, sp)
    dt = time.time() - t
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f"{dataset}{'_chat' if chat else ''}_d{'default' if depth is None else depth}")
    with open(stem + ".raw.jsonl", "w") as f:
        for x, p, o in zip(tasks, prompts, outs):  # (a direct completion's solution starts with its prompt)
            sol = ("" if chat else p) + cut(_text(tok, o), stops)
            f.write(json.dumps({"task_id": x["task_id"], "entry_point": x["entry_point"], "solution": sol}) + "\n")
    t = time.time()
    status = (score or run_evalplus)(evalplus, dataset, path, stem + ".raw.jsonl", stem + ".jsonl")
    base = [int(status[x["task_id"]][0] == "pass") for x in tasks]
    plus = [int(status[x["task_id"]][0] == status[x["task_id"]][1] == "pass") for x in tasks]
    return {"pass@1": sum(base) / len(tasks), "pass@1_plus": sum(plus) / len(tasks), "n": len(tasks),
            "prompt": "chat" if chat else "base", "max_new_tokens": max_new_tokens, "data": os.path.basename(path),
            "gen_seconds": dt, "gen_tokens": sum(o["meta_info"]["completion_tokens"] for o in outs),
            "eval_seconds": time.time() - t, "samples": stem + ".jsonl", "items": "".join(map(str, base)),
            "items_plus": "".join(map(str, plus)),
            "items_digest": items_digest((x["task_id"], p) for x, p in zip(tasks, prompts))}


def _code_dir(a) -> str:
    return a.code_dir or (os.path.dirname(os.path.abspath(a.out)) if a.out else ".")


# the runner's call of each task (accuracy.py): (adapter, depth, the runner's arguments) -> result
RUNS = {
    name: (lambda ev, d, a, _ds=ds, _chat=chat: evalplus_task(ev, a.data_dir, d, _ds, a.evalplus, _code_dir(a),
                                                             chat=_chat))
    for name, ds, chat in (("humaneval", "humaneval", False), ("mbpp", "mbpp", False),
                           ("humaneval_chat", "humaneval", True), ("mbpp_chat", "mbpp", True))
}
