"""Token prompts for the serving suites' ``--prompts-file`` (``scripts/bench_serving.py``): real text, tokenized once with a
model's own tokenizer (transformers, no remote code), through its chat template when it has one.

  python -m simpleloop.bench text prompts MODEL_DIR --texts prompts.jsonl --out prompts_model.json
      [--fields instruction,context] [--num 2048] [--max-tokens 1024] [--seed 0]
      [--template auto|chat|chatml|raw] [--stop-token TOKEN ...]
  (python scripts/make_prompts_file.py takes the same arguments)

``--texts`` is a JSON-lines file; a record's prompt is its ``--fields`` joined by blank lines
(empty fields skipped). The same ``--seed`` picks the same records, in the same order, for
every model; prompts over ``--max-tokens`` are dropped (and counted), so the files of two
models may differ in a few records.

Templates: ``chat`` is the tokenizer's chat template (one user turn, generation prompt added);
``chatml`` writes ``<|im_start|>user\\n...<|im_end|>\\n<|im_start|>assistant\\n`` for tokenizers
that have those tokens but ship no template; ``raw`` is the tokenizer's plain encoding.
``auto`` takes the first of the three that applies.

The file also carries the stop token ids for ``--stop-at-eos``: the eos ids of
generation_config.json and config.json, the tokenizer's eos token, and any ``--stop-token``.
Compute nodes are offline: run this where the tokenizer files are, once per model.
"""

from __future__ import annotations

import argparse
import json
import os
import random

__all__ = ["read_texts", "eos_ids", "pick_template", "encode", "main"]


def read_texts(path: str, fields: list[str]) -> list[str]:
    texts = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            parts = [str(rec[k]).strip() for k in fields if rec.get(k)]
            if parts:
                texts.append("\n\n".join(parts))
    return texts


def eos_ids(model_dir: str, tok, extra: list[str]) -> list[int]:
    ids: set[int] = set()

    def add(v):
        if isinstance(v, int):
            ids.add(v)
        elif isinstance(v, (list, tuple)):
            ids.update(int(x) for x in v)

    for name in ("generation_config.json", "config.json"):
        path = os.path.join(model_dir, name)
        if os.path.exists(path):
            cfg = json.load(open(path))
            add(cfg.get("eos_token_id"))
            add((cfg.get("text_config") or {}).get("eos_token_id"))
    add(tok.eos_token_id)
    unk = tok.unk_token_id
    for t in extra:
        i = tok.convert_tokens_to_ids(t)
        if i is None or (i == unk and t != tok.unk_token):
            raise SystemExit(f"--stop-token {t!r} is not a token of this tokenizer")
        ids.add(i)
    return sorted(i for i in ids if 0 <= i < len(tok))


def pick_template(tok, want: str) -> str:
    if want != "auto":
        return want
    if getattr(tok, "chat_template", None):
        return "chat"
    vocab = tok.get_vocab()
    return "chatml" if "<|im_start|>" in vocab and "<|im_end|>" in vocab else "raw"


def encode(tok, text: str, template: str) -> list[int]:
    if template == "chat":
        for content in (text, [{"type": "text", "text": text}]):  # multimodal templates take content parts
            try:
                out = tok.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                              tokenize=True)
            except Exception:  # noqa: BLE001 - try the other content form
                continue
            if isinstance(out, dict) or hasattr(out, "input_ids"):
                out = out["input_ids"]
            return list(out)
        raise SystemExit("the chat template takes neither a string nor a list of text parts as content")
    if template == "chatml":
        text = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
        return list(tok(text, add_special_tokens=False)["input_ids"])
    return list(tok(text)["input_ids"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--texts", required=True, help="JSON lines, one record per prompt")
    p.add_argument("--out", required=True)
    p.add_argument("--fields", default="instruction,context", type=lambda s: s.split(","))
    p.add_argument("--num", type=int, default=2048)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--template", default="auto", choices=["auto", "chat", "chatml", "raw"])
    p.add_argument("--stop-token", action="append", default=[], help="another stop token (its text), repeatable")
    a = p.parse_args(argv)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=False)
    texts = read_texts(a.texts, a.fields)
    random.Random(a.seed).shuffle(texts)
    template = pick_template(tok, a.template)
    prompts, dropped = [], 0
    for text in texts:
        if len(prompts) == a.num:
            break
        ids = encode(tok, text, template)
        if 0 < len(ids) <= a.max_tokens:
            prompts.append(ids)
        else:
            dropped += 1
    stops = eos_ids(a.model, tok, a.stop_token)
    lens = sorted(len(x) for x in prompts)
    out = dict(model=os.path.basename(a.model.rstrip("/")), source=os.path.basename(a.texts), fields=a.fields,
               template=template, seed=a.seed, max_tokens=a.max_tokens, num_dropped=dropped, eos_token_ids=stops,
               prompts=prompts)
    with open(a.out, "w") as f:
        json.dump(out, f)
    print(f"{out['model']}: {len(prompts)} prompts ({dropped} over {a.max_tokens} tokens dropped), template {template}, "
          f"tokens mean {sum(lens) / max(len(lens), 1):.0f} p50 {lens[len(lens) // 2]} p90 {lens[len(lens) * 9 // 10]} "
          f"max {lens[-1]}, stop ids {stops} ({[tok.convert_ids_to_tokens(i) for i in stops]})")
    print("first prompt:", repr(tok.decode(prompts[0])[:300]))


if __name__ == "__main__":
    main()
