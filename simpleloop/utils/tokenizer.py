"""Tokenizer loading that never executes checkpoint-provided code.

Some looped checkpoints (e.g. IQuest-Coder-Loop) name a custom tokenizer class that
is a thin wrapper around a plain SentencePiece model. When transformers refuses to
load such a tokenizer without ``trust_remote_code``, we fall back to the
checkpoint's ``tokenizer.json`` or to a minimal SentencePiece tokenizer with the same
encode/decode behaviour: added (special) tokens are matched verbatim, every other
span goes through ``SentencePieceProcessor.encode``. It also carries the checkpoint's chat
template (``chat_template.jinja``, else ``tokenizer_config.json``'s) and renders it as
transformers does.
"""

from __future__ import annotations

import json
import logging
import os
import re

logger = logging.getLogger(__name__)


class SentencePieceTokenizer:
    def __init__(self, model_dir: str):
        import sentencepiece as spm

        self.sp = spm.SentencePieceProcessor(model_file=os.path.join(model_dir, "tokenizer.model"))
        cfg_path = os.path.join(model_dir, "tokenizer_config.json")
        cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
        decoder = cfg.get("added_tokens_decoder", {})
        self.added = {v["content"]: int(k) for k, v in decoder.items()}
        self.id_to_added = {i: s for s, i in self.added.items()}
        # added tokens marked special (end of turn, control tokens): left out by decode(skip_special_tokens=True)
        self.special_ids = {int(k) for k, v in decoder.items() if v.get("special")}
        self._split = (
            re.compile("(" + "|".join(re.escape(s) for s in sorted(self.added, key=len, reverse=True)) + ")")
            if self.added
            else None
        )
        eos = cfg.get("eos_token")
        eos = eos.get("content") if isinstance(eos, dict) else eos
        self.eos_token_id = self.added.get(eos, self.sp.piece_to_id(eos)) if eos else None
        # the strings a chat template may use, as transformers passes them (special_tokens_map)
        self.special_tokens_map = {}
        for name in ("bos_token", "eos_token", "unk_token", "pad_token"):
            v = cfg.get(name)
            v = v.get("content") if isinstance(v, dict) else v
            if isinstance(v, str):
                self.special_tokens_map[name] = v
        self.chat_template = _chat_template(model_dir, cfg)

    def encode(self, text: str) -> list[int]:
        if self._split is None:
            return self.sp.encode(text)
        ids: list[int] = []
        for part in self._split.split(text):
            if part:
                ids.extend([self.added[part]] if part in self.added else self.sp.encode(part))
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        out, run = [], []
        for i in ids:
            if i in self.id_to_added:
                out.append(self.sp.decode(run))
                if not (skip_special_tokens and i in self.special_ids):
                    out.append(self.id_to_added[i])
                run = []
            else:
                run.append(i)
        out.append(self.sp.decode(run))
        return "".join(out)

    def apply_chat_template(self, conversation: list[dict], tokenize: bool = True, add_generation_prompt: bool = False,
                            return_dict: bool = False, chat_template: str | None = None, tools: list | None = None,
                            documents: list | None = None, **kwargs):
        """The conversation through the chat template, rendered by transformers' own renderer (its
        sandbox, filters and template variables), then encoded without added special tokens as
        ``PreTrainedTokenizerBase.apply_chat_template`` does."""
        if return_dict:
            raise ValueError("return_dict is not supported by this tokenizer")
        template = chat_template or self.chat_template
        if not template:
            raise ValueError("this tokenizer has no chat template")
        variables = {**self.special_tokens_map, **kwargs}
        try:
            from transformers.utils.chat_template_utils import render_jinja_template
        except ImportError:  # transformers before render_jinja_template: its compiled template, rendered directly
            from transformers.utils.chat_template_utils import _compile_jinja_template

            text = _compile_jinja_template(template).render(messages=conversation, tools=tools, documents=documents,
                                                            add_generation_prompt=add_generation_prompt, **variables)
        else:
            rendered, _ = render_jinja_template(conversations=[conversation], tools=tools, documents=documents,
                                                chat_template=template, add_generation_prompt=add_generation_prompt,
                                                **variables)
            text = rendered[0]
        return self.encode(text) if tokenize else text


def _chat_template(model_dir: str, cfg: dict) -> str | None:
    """The checkpoint's chat template: ``chat_template.jinja`` when present (transformers prefers it),
    else ``tokenizer_config.json``'s (a string, or a list of named templates: the "default" one)."""
    path = os.path.join(model_dir, "chat_template.jinja")
    if os.path.exists(path):
        with open(path) as f:
            return f.read()
    t = cfg.get("chat_template")
    if isinstance(t, list):
        named = {d.get("name"): d.get("template") for d in t if isinstance(d, dict)}
        t = named.get("default")
    return t if isinstance(t, str) else None


def load_tokenizer(path: str):
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    try:
        # trust_remote_code=False also avoids transformers' interactive y/N prompt.
        return AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    except ValueError as e:
        if "custom code" not in str(e):
            raise
    if os.path.exists(os.path.join(path, "tokenizer.json")):
        logger.warning("tokenizer class needs remote code; using tokenizer.json instead")
        return PreTrainedTokenizerFast(tokenizer_file=os.path.join(path, "tokenizer.json"))
    if os.path.exists(os.path.join(path, "tokenizer.model")):
        logger.warning("tokenizer class needs remote code; using a plain SentencePiece tokenizer")
        return SentencePieceTokenizer(path)
    raise ValueError(f"cannot load the tokenizer in {path} without running its custom code")
