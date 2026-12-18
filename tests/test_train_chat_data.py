"""SFT chat data (simpleloop/train/data.py): conversations rendered through the chat template with a loss mask
on the assistant responses only, masks carried through ``mix``, and docs packing (whole conversations per
micro-batch, padded). CPU, tiny word-level tokenizers, no checkpoints."""

from __future__ import annotations

import gzip
import json
import logging
import os

import numpy as np
import pytest

from simpleloop.train.data import PackedTokens, docs_path, main, mask_path, mix, prepare, prepare_chat

# a word-level tokenizer: the ChatML markers, the newline and the role names are tokens of their own, so a
# rendered conversation reads back word by word
WORDS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "\n", "system", "user", "assistant", "<unk>"]
WORDS += [f"w{i}" for i in range(1, 60)]
EOS = 0  # <|endoftext|>: the end-of-document token (tokenizer_config.json's eos_token)
CHATML = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
# a template that rewrites history, as reasoning templates drop the reasoning of earlier turns: an assistant
# message that is not the last keeps only its last word. ``mark`` (a template kwarg) changes the generation
# prompt so that it is no prefix of the rendered turn; content w58 makes it raise.
REWRITE = ("{% for m in messages %}{% if m['content'] == 'w58' %}{{ raise_exception('w58 is refused') }}{% endif %}"
           "<|im_start|>{{ m['role'] }}\n{% if m['role'] == 'assistant' and not loop.last %}"
           "{{ m['content'].split(' ')[-1] }}{% else %}{{ m['content'] }}{% endif %}<|im_end|>\n{% endfor %}"
           "{% if add_generation_prompt %}<|im_start|>assistant\n{% if mark is defined %}w59\n{% endif %}{% endif %}")


def _tok_dir(path, template=CHATML):
    from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers

    os.makedirs(path)
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(" ", "removed"),
                                                 pre_tokenizers.Split("\n", "isolated")])
    tok.add_special_tokens([AddedToken(w, special=True, normalized=False) for w in WORDS[:3]])
    tok.save(os.path.join(path, "tokenizer.json"))
    cfg = {"eos_token": "<|endoftext|>", **({"chat_template": template} if template else {})}
    with open(os.path.join(path, "tokenizer_config.json"), "w") as f:
        json.dump(cfg, f)
    return str(path)


def _jsonl(path, records, gz=False):
    with (gzip.open if gz else open)(path, "wt", encoding="utf-8") as f:
        f.write("".join(json.dumps(r) + "\n" for r in records))
    return str(path)


def _docs(out, name):
    """The documents of ``<out>/<name>.bin`` as text, target tokens in brackets (the newline as \\n),
    each with its end-of-document token."""
    path = os.path.join(out, f"{name}.bin")
    ids, mask = np.fromfile(path, dtype=np.uint32), np.fromfile(mask_path(path), dtype=np.uint8)
    ends = np.load(docs_path(path))
    assert len(mask) == len(ids) and ends[-1] == len(ids)
    assert (ids[ends - 1] == EOS).all() and (mask[ends - 1] == 0).all()  # the separator: never a target
    out_docs = []
    for a, b in zip([0, *ends[:-1]], ends):
        words = [WORDS[i].replace("\n", "\\n") for i in ids[a:b]]
        out_docs.append(" ".join(f"[{w}]" if m else w for w, m in zip(words, mask[a:b])))
    return out_docs


def _turn(role, content, target=False):
    """A ChatML turn as ``_docs`` shows it: the assistant's content, <|im_end|> and newline in brackets
    when it is a target."""
    body = [*content.split(" "), "<|im_end|>", "\\n"]
    return " ".join(["<|im_start|>", role, "\\n", *(f"[{w}]" if target else w for w in body)])


def _msg(role, content, **kw):
    return {"role": role, "content": content, **kw}


MULTI = [_msg("system", "w1"), _msg("user", "w2 w3"), _msg("assistant", "w4"), _msg("user", "w5"),
         _msg("assistant", "w6 w7")]


# ------------------------------------------------------------------------------ masks
def test_multi_turn_masks_cover_every_assistant_response_and_its_end_of_turn(tmp_path):
    tok = _tok_dir(tmp_path / "tok")
    raw = _jsonl(tmp_path / "raw.jsonl", [{"messages": MULTI}])
    man = prepare_chat(tok, str(tmp_path / "out"), [f"sft:{raw}"])
    assert _docs(tmp_path / "out", "sft") == [" ".join([
        _turn("system", "w1"), _turn("user", "w2 w3"), _turn("assistant", "w4", True), _turn("user", "w5"),
        _turn("assistant", "w6 w7", True), "<|endoftext|>"])]
    src = man["sources"]["sft"]
    assert src["format"] == "chat" and src["loss_mask"] == mask_path(src["bin"])
    assert (src["conversations"], src["docs"], src["trained_tokens"], src["fallback_conversations"]) == (1, 1, 7, 0)
    assert src["tokens"] == 33 and src["train_on"] == "all" and src["template"] == "checkpoint"
    assert src["skipped_conversations"] == {} and src["skipped_turns"] == {} and src["dropped_max_tokens"] == 0
    assert man["eos_id"] == EOS and src["eos_id"] == EOS and "tokenizer.json" in src["tokenizer_fingerprint"]


def test_weight_zero_and_train_on_last(tmp_path):
    tok = _tok_dir(tmp_path / "tok")
    weighted = [dict(m, weight=0) if m["content"] == "w4" else m for m in MULTI]
    raw = _jsonl(tmp_path / "raw.jsonl", [{"messages": weighted}])
    prepare_chat(tok, str(tmp_path / "w"), [f"sft:{raw}"])
    shown = _docs(tmp_path / "w", "sft")[0]
    assert "[w4]" not in shown and shown.count("[") == 4  # w6 w7 <|im_end|> \n
    raw2 = _jsonl(tmp_path / "raw2.jsonl", [{"messages": MULTI}])
    man = prepare_chat(tok, str(tmp_path / "l"), [f"sft:{raw2}"], train_on="last")
    assert _docs(tmp_path / "l", "sft") == [shown] and man["sources"]["sft"]["train_on"] == "last"
    # the last assistant message of weight 0 under train_on="last": nothing is trained, the conversation is skipped
    last0 = [*MULTI[:-1], dict(MULTI[-1], weight=0)]
    raw3 = _jsonl(tmp_path / "raw3.jsonl", [{"messages": last0}, {"messages": MULTI}])
    src = prepare_chat(tok, str(tmp_path / "l0"), [f"sft:{raw3}"], train_on="last")["sources"]["sft"]
    assert src["skipped_conversations"] == {"no_trained_turn": 1} and src["docs"] == 1


def test_prompt_completion_and_sharegpt_records(tmp_path):
    tok = _tok_dir(tmp_path / "tok")
    raw = _jsonl(tmp_path / "pc.jsonl", [
        {"prompt": "w1", "completion": "w2"},
        {"system": "w3", "prompt": "w4", "response": "w5"},
        {"prompt": "w6", "output": "w7"},
        # (TRL's conversational form: lists of messages; the prompt's assistant messages are not trained)
        {"prompt": [_msg("user", "w8"), _msg("assistant", "w9"), _msg("user", "w10")],
         "completion": [_msg("assistant", "w11")]},
    ])
    prepare_chat(tok, str(tmp_path / "out"), [f"pc:{raw}"])
    assert _docs(tmp_path / "out", "pc") == [
        " ".join([_turn("user", "w1"), _turn("assistant", "w2", True), "<|endoftext|>"]),
        " ".join([_turn("system", "w3"), _turn("user", "w4"), _turn("assistant", "w5", True), "<|endoftext|>"]),
        " ".join([_turn("user", "w6"), _turn("assistant", "w7", True), "<|endoftext|>"]),
        " ".join([_turn("user", "w8"), _turn("assistant", "w9"), _turn("user", "w10"), _turn("assistant", "w11", True),
                  "<|endoftext|>"]),
    ]
    share = _jsonl(tmp_path / "sg.jsonl.gz", [
        {"conversations": [{"from": "system", "value": "w1"}, {"from": "human", "value": "w2 w3"},
                           {"from": "gpt", "value": "w4"}, {"from": "human", "value": "w5"},
                           {"from": "gpt", "value": "w6 w7"}]},
    ], gz=True)
    oai = _jsonl(tmp_path / "oai.jsonl", [{"messages": MULTI}])
    prepare_chat(tok, str(tmp_path / "out"), [f"sg:{share}", f"oai:{oai}"])
    assert _docs(tmp_path / "out", "sg") == _docs(tmp_path / "out", "oai")
    # a named field: the list of messages it holds (OpenAI or ShareGPT keys)
    fld = _jsonl(tmp_path / "fld.jsonl", [{"id": 1, "dialog": MULTI}, {"dialog": [{"from": "human", "value": "w1"},
                                                                                  {"from": "gpt", "value": "w2"}]}])
    man = prepare_chat(tok, str(tmp_path / "out"), [f"fld:{fld}:dialog"])
    assert _docs(tmp_path / "out", "fld")[0] == _docs(tmp_path / "out", "oai")[0]
    assert man["sources"]["fld"]["field"] == "dialog" and man["sources"]["fld"]["docs"] == 2


def test_a_template_that_rewrites_history_falls_back_to_one_document_per_turn(tmp_path, caplog):
    tok = _tok_dir(tmp_path / "tok", template=REWRITE)
    two = [_msg("user", "w1"), _msg("assistant", "w2 w3"), _msg("user", "w4"), _msg("assistant", "w5 w6")]
    one = [_msg("user", "w7"), _msg("assistant", "w8 w9")]
    raw = _jsonl(tmp_path / "raw.jsonl", [{"messages": two}, {"messages": one}])
    man = prepare_chat(tok, str(tmp_path / "out"), [f"sft:{raw}"])
    assert _docs(tmp_path / "out", "sft") == [
        # the first turn as it was generated (all of its words), then the whole conversation trained on its last turn
        " ".join([_turn("user", "w1"), _turn("assistant", "w2 w3", True), "<|endoftext|>"]),
        " ".join([_turn("user", "w1"), _turn("assistant", "w3"), _turn("user", "w4"), _turn("assistant", "w5 w6", True),
                  "<|endoftext|>"]),
        # one assistant turn: nothing is rewritten, no fallback
        " ".join([_turn("user", "w7"), _turn("assistant", "w8 w9", True), "<|endoftext|>"]),
    ]
    src = man["sources"]["sft"]
    assert (src["conversations"], src["docs"], src["fallback_conversations"]) == (2, 3, 1)
    # a generation prompt that is no prefix of the rendered turn: the turn is skipped (and template_kwargs reach the
    # template)
    with caplog.at_level(logging.WARNING):
        man = prepare_chat(tok, str(tmp_path / "mark"), [f"sft:{raw}"], template_kwargs={"mark": 1}, train_on="last")
    assert "2 turns skipped" in caplog.text and "enable_thinking" in caplog.text
    src = man["sources"]["sft"]
    assert src["docs"] == 0 and src["skipped_turns"] == {"prompt_not_prefix": 2}
    assert src["skipped_conversations"] == {"no_trained_tokens": 2} and src["template_kwargs"] == {"mark": 1}


def test_skipped_records_are_counted_by_reason(tmp_path, caplog):
    tok = _tok_dir(tmp_path / "tok", template=REWRITE)
    good = {"messages": [_msg("user", "w1"), _msg("assistant", "w2")]}
    raw = _jsonl(tmp_path / "raw.jsonl", [
        {"text": "w1"}, [1, 2], {"messages": []},  # not conversations
        {"conversations": [{"from": "alien", "value": "w1"}, {"from": "gpt", "value": "w2"}]},
        {"messages": [_msg("user", "w1"), _msg("assistant", "w2", weight=0.5)]},
        {"messages": [_msg("assistant", "w1"), _msg("user", "w2")]},  # (an assistant message without a prompt)
        {"messages": [_msg("user", "w1"), _msg("assistant", "w2", weight=0)]},
        {"messages": [_msg("user", "w1")]},
        {"messages": [_msg("user", "w58"), _msg("assistant", "w2")]},  # the template raises
        good, good,
    ])
    with caplog.at_level(logging.WARNING):
        man = prepare_chat(tok, str(tmp_path / "out"), [f"sft:{raw}"])
    src = man["sources"]["sft"]
    assert src["conversations"] == 11 and src["docs"] == 2
    assert src["skipped_conversations"] == {"not_a_conversation": 3, "unknown_role": 1, "bad_weight": 1,
                                            "no_trained_turn": 3, "template_error": 1}
    assert "w58 is refused" in caplog.text
    with pytest.raises(ValueError, match="no record .* is a conversation"):
        prepare_chat(tok, str(tmp_path / "out"), [f"bad:{_jsonl(tmp_path / 'bad.jsonl', [{'text': 'w1'}])}"])
    man = prepare_chat(tok, str(tmp_path / "out2"), [f"sft:{raw}"], max_docs=4)
    assert man["sources"]["sft"]["conversations"] == 4 and man["sources"]["sft"]["docs"] == 0


def test_max_tokens_drops_longer_documents(tmp_path):
    tok = _tok_dir(tmp_path / "tok")
    short = {"messages": [_msg("user", "w1"), _msg("assistant", "w2")]}  # 12 tokens and the end-of-document token
    long = {"messages": [_msg("user", "w1 w2 w3"), _msg("assistant", "w4 w5")]}  # 15 + 1
    raw = _jsonl(tmp_path / "raw.jsonl", [short, long, short])
    for limit, docs in ((13, 2), (12, 0), (16, 3), (None, 3)):
        man = prepare_chat(tok, str(tmp_path / f"o{limit}"), [f"sft:{raw}"], max_tokens=limit)
        src = man["sources"]["sft"]
        assert (src["docs"], src["dropped_max_tokens"], src["max_tokens"]) == (docs, 3 - docs, limit)
        assert src["tokens"] == sum(len(d.split(" ")) for d in (_docs(tmp_path / f"o{limit}", "sft") if docs else []))


def test_chat_template_file_cli_and_refusals(tmp_path, capsys):
    bare = _tok_dir(tmp_path / "bare", template=None)
    raw = _jsonl(tmp_path / "raw.jsonl", [{"messages": MULTI}])
    with pytest.raises(ValueError, match="no chat template"):
        prepare_chat(bare, str(tmp_path / "out"), [f"sft:{raw}"])
    (tmp_path / "chatml.jinja").write_text(CHATML)
    main(["chat", "--tokenizer", bare, "--out", str(tmp_path / "out"), "--source", f"sft:{raw}",
          "--chat-template", str(tmp_path / "chatml.jinja"), "--template-kwargs", '{"enable_thinking": false}',
          "--train-on", "last", "--max-tokens", "64"])
    man = json.loads((tmp_path / "out" / "manifest.json").read_text())
    src = man["sources"]["sft"]
    assert src["template"] == "chatml.jinja" and src["template_kwargs"] == {"enable_thinking": False}
    assert src["train_on"] == "last" and src["max_tokens"] == 64 and src["trained_tokens"] == 4
    assert '"format": "chat"' in capsys.readouterr().out
    for kw, match in ((dict(train_on="first"), "train_on"), (dict(max_tokens=1), "max_tokens"),
                      (dict(template_kwargs={"add_generation_prompt": True}), "must not set"),
                      (dict(template_kwargs=["x"]), "dict")):
        with pytest.raises(ValueError, match=match):
            prepare_chat(bare, str(tmp_path / "out"), [f"sft:{raw}"], chat_template=str(tmp_path / "chatml.jinja"),
                         **kw)
    for spec in ("train:x", "val_a:x", "a/b:x", "nocolon"):
        with pytest.raises(ValueError):
            prepare_chat(bare, str(tmp_path / "out"), [spec])


TOOLS = [{"type": "function", "function": {"name": "w40", "parameters": {"type": "object"}}}]


def test_record_tools_reach_the_template(tmp_path):
    tools_system = ("{% if tools %}<|im_start|>system\n{% for t in tools %}{{ t['function']['name'] }}{% endfor %}"
                    "<|im_end|>\n{% endif %}")
    tok = _tok_dir(tmp_path / "tok", template=tools_system + CHATML)
    raw = _jsonl(tmp_path / "raw.jsonl", [{"messages": MULTI[1:3], "tools": TOOLS}, {"messages": MULTI[1:3]}])
    prepare_chat(tok, str(tmp_path / "out"), [f"sft:{raw}"])
    assert _docs(tmp_path / "out", "sft") == [
        " ".join([_turn("system", "w40"), _turn("user", "w2 w3"), _turn("assistant", "w4", True), "<|endoftext|>"]),
        " ".join([_turn("user", "w2 w3"), _turn("assistant", "w4", True), "<|endoftext|>"])]


def test_parquet_records_read_as_jsonl(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    tok = _tok_dir(tmp_path / "tok")
    weighted = [dict(m, weight=0) if m["content"] == "w4" else m for m in MULTI]  # (a struct field most rows lack)
    recs = [{"messages": weighted}, {"messages": MULTI}, {"prompt": "w1", "completion": "w2"}]
    pq.write_table(pa.Table.from_pylist(recs[:2]), tmp_path / "raw1.parquet")  # (from_pylist: the first row's columns)
    pq.write_table(pa.Table.from_pylist(recs[2:]), tmp_path / "raw2.parquet")
    js = _jsonl(tmp_path / "r.jsonl", recs)
    prepare_chat(tok, str(tmp_path / "out"), [f"pq:{tmp_path / 'raw*.parquet'}", f"js:{js}"])
    assert _docs(tmp_path / "out", "pq") == _docs(tmp_path / "out", "js") and len(_docs(tmp_path / "out", "pq")) == 3
    # a named field: only that column (and tools) is read
    recs = [{"id": 1, "dialog": MULTI[1:3], "tools": TOOLS}, {"id": 2, "dialog": MULTI, "tools": None}]
    pq.write_table(pa.Table.from_pylist(recs), tmp_path / "f.parquet")
    man = prepare_chat(tok, str(tmp_path / "out"), [f"f:{tmp_path / 'f.parquet'}:dialog"])
    assert man["sources"]["f"]["docs"] == 2 and man["sources"]["f"]["field"] == "dialog"


def test_sentencepiece_tokenizers_name_their_eos_token():
    spm = pytest.importorskip("sentencepiece")
    import io
    import tempfile

    from simpleloop.train.data import _token_lookup
    from simpleloop.utils.tokenizer import SentencePieceTokenizer

    with tempfile.TemporaryDirectory() as d:
        model = io.BytesIO()
        spm.SentencePieceTrainer.train(sentence_iterator=iter(["hello world", "the loop ends"] * 20),
                                       model_writer=model, vocab_size=20, model_type="unigram", hard_vocab_limit=False,
                                       minloglevel=2)
        with open(os.path.join(d, "tokenizer.model"), "wb") as f:
            f.write(model.getvalue())
        n = spm.SentencePieceProcessor(model_proto=model.getvalue()).get_piece_size()
        with open(os.path.join(d, "tokenizer_config.json"), "w") as f:
            json.dump({"added_tokens_decoder": {str(n): {"content": "<|im_end|>", "special": True}}}, f)
        look = _token_lookup(SentencePieceTokenizer(d))
        assert look("<|im_end|>") == n and look("</s>") is not None and look("<no such piece>") is None


# ------------------------------------------------------------------------------- mix
def _mixed(tmp_path, masked: bool):
    """A data directory of one text source and (``masked``) one chat source, prepared and mixed."""
    tok, out = _tok_dir(tmp_path / "tok"), str(tmp_path / "data")
    text = _jsonl(tmp_path / "text.jsonl", [{"text": " ".join(f"w{1 + (i * 7 + j) % 50}" for j in range(3 + i % 9))}
                                             for i in range(60)])
    prepare(tok, out, [f"text:{text}:text"])
    if masked:
        convs = [{"messages": [_msg("system", f"w{1 + i % 50}"), _msg("user", f"w{1 + (i * 3) % 50} w{2 + i % 40}"),
                               _msg("assistant", " ".join(f"w{1 + (i + j) % 50}" for j in range(1 + i % 4)))]}
                 for i in range(40)]
        prepare_chat(tok, out, [f"chat:{_jsonl(tmp_path / 'chat.jsonl', convs)}"])
    return out, mix(out, val_tokens=80, block=48, seed=3)


def test_mix_cuts_masks_like_the_tokens(tmp_path):
    out, man = _mixed(tmp_path, masked=True)
    src_docs = {}  # document tokens -> its mask, from the sources
    for name in ("text", "chat"):
        ids = np.fromfile(os.path.join(out, f"{name}.bin"), dtype=np.uint32)
        mp = mask_path(os.path.join(out, f"{name}.bin"))
        mask = np.fromfile(mp, dtype=np.uint8) if os.path.exists(mp) else np.ones(len(ids), dtype=np.uint8)
        assert name == "chat" or not os.path.exists(mp)
        ends = np.load(docs_path(os.path.join(out, f"{name}.bin")))
        for a, b in zip([0, *ends[:-1]], ends):
            src_docs.setdefault(tuple(ids[a:b]), set()).add(tuple(mask[a:b]))
    n_docs = 0
    for fn in ("train.bin", "val_text.bin", "val_chat.bin"):
        path = os.path.join(out, fn)
        ids, mask = np.fromfile(path, dtype=np.uint32), np.fromfile(mask_path(path), dtype=np.uint8)
        ends = np.load(docs_path(path))
        assert len(mask) == len(ids) and ends[-1] == len(ids)
        for a, b in zip([0, *ends[:-1]], ends):
            assert tuple(mask[a:b]) in src_docs[tuple(ids[a:b])]  # every document keeps its own mask
            n_docs += 1
    assert n_docs == 100  # (60 text documents, 40 conversations: each once, on one side of the split)
    # the held-out tails: the sources' last tokens, the mask cut at the same offset (ones for the text source)
    for name in ("text", "chat"):
        val = os.path.join(out, f"val_{name}.bin")
        n_val = len(np.fromfile(val, dtype=np.uint32))
        want = (np.fromfile(mask_path(os.path.join(out, "chat.bin")), dtype=np.uint8)[-n_val:] if name == "chat"
                else np.ones(n_val, dtype=np.uint8))
        assert np.array_equal(np.fromfile(mask_path(val), dtype=np.uint8), want)
        assert man["mix"]["per_source"][name]["val_loss_mask"] == os.path.abspath(mask_path(val))
    assert man["mix"]["loss_mask"] == os.path.abspath(mask_path(os.path.join(out, "train.bin")))
    assert man["mix"]["masked_sources"] == ["chat"]
    assert PackedTokens(os.path.join(out, "train.bin"), EOS, 64, 64).packing == "docs"


def test_mix_without_masked_sources_writes_no_mask(tmp_path):
    out, man = _mixed(tmp_path, masked=False)
    files = sorted(os.listdir(out))
    assert not any(f.endswith(".mask.bin") for f in files)
    assert "loss_mask" not in man["mix"] and "masked_sources" not in man["mix"]
    assert all("val_loss_mask" not in s for s in man["mix"]["per_source"].values())
    assert PackedTokens(os.path.join(out, "train.bin"), EOS, 16, 16).packing == "stream"
    before = {f: open(os.path.join(out, f), "rb").read() for f in files}
    # a mask an earlier mix left is removed (it would be taken for this mix's), and the rest is the same, byte for byte
    for f in ("train.mask.bin", "val_text.mask.bin"):
        open(os.path.join(out, f), "wb").write(b"\x01")
    mix(out, val_tokens=80, block=48, seed=3)
    assert {f: open(os.path.join(out, f), "rb").read() for f in sorted(os.listdir(out))} == before
    # the same text source given an all-ones mask: the same tokens and document ends, and a mask of ones
    n_text = os.path.getsize(os.path.join(out, "text.bin")) // 4
    np.ones(n_text, dtype=np.uint8).tofile(mask_path(os.path.join(out, "text.bin")))
    man = mix(out, val_tokens=80, block=48, seed=3)
    for f in ("train.bin", "train.docs.npy", "val_text.bin", "val_text.docs.npy"):
        assert open(os.path.join(out, f), "rb").read() == before[f]
    assert (np.fromfile(os.path.join(out, "train.mask.bin"), dtype=np.uint8) == 1).all()
    assert man["mix"]["masked_sources"] == ["text"]
    # prepare writing the source again (without a mask) removes the one left next to it
    prepare(str(tmp_path / "tok"), out, [f"text:{tmp_path / 'text.jsonl'}:text"])
    assert not os.path.exists(mask_path(os.path.join(out, "text.bin")))


# ---------------------------------------------------------------------- docs packing
def _packed_file(tmp_path, doc_lens, prompt_lens, name="d.bin"):
    """Documents of the given lengths (each: a prompt of mask 0, a response of mask 1, the eos token of mask
    0), token ids distinct and > 0 but the eos token."""
    ids, mask, ends, nxt = [], [], [], 1
    for n, p in zip(doc_lens, prompt_lens):
        ids += list(range(nxt, nxt + n - 1)) + [EOS]
        mask += [0] * p + [1] * (n - 1 - p) + [0]
        nxt += n - 1
        ends.append(len(ids))
    path = str(tmp_path / name)
    np.asarray(ids, dtype=np.uint32).tofile(path)
    np.asarray(mask, dtype=np.uint8).tofile(mask_path(path))
    np.save(docs_path(path), np.asarray(ends, dtype=np.int64))
    return path, np.asarray(ids), np.asarray(mask), np.asarray(ends)


def _reference_labels(ids, mask, ends, a, b):
    """Labels of the file's tokens [a, b): the next token, -100 at a document's last token and where the next
    token is not a target."""
    last = set((ends - 1).tolist())
    return [int(ids[p + 1]) if p not in last and mask[p + 1] else -100 for p in range(a, b)]


def test_docs_packing_keeps_whole_documents_and_pads(tmp_path, caplog):
    lens, prompts = [5, 4, 7, 3, 12, 2], [2, 1, 3, 1, 4, 0]
    path, ids, mask, ends = _packed_file(tmp_path, lens, prompts)
    with caplog.at_level(logging.WARNING):
        pt = PackedTokens(path, EOS, 10, 64)
    assert pt.packing == "docs" and len(pt) == 4
    assert "1 documents are longer than a micro-batch" in caplog.text  # (the 12-token one, once, at construction)
    # windows: [5, 4] + 1 pad | [7, 3] | the first 10 tokens of the long document | its last 2 + [2] + 6 pad
    spans, seqs, pads = [(0, 9), (9, 19), (19, 29), (29, 33)], [[5, 4, 1], [7, 3], [10], [2, 2, 6]], [1, 0, 0, 6]
    for i, ((a, b), want_lens, pad) in enumerate(zip(spans, seqs, pads)):
        mb = pt.micro_batch(i)
        assert len(mb.input_ids) == 10 and mb.seq_lens == want_lens and mb.num_pad == pad
        assert mb.input_ids.tolist() == ids[a:b].tolist() + [EOS] * pad
        assert mb.labels.tolist() == _reference_labels(ids, mask, ends, a, b) + [-100] * pad
        assert mb.positions.tolist() == [k for n in want_lens for k in range(n)]
    mb = pt.micro_batch(0)
    # by hand: prompt tokens 1, 2 (mask 0) predict 2 (no target) and 3 (a target) ...
    assert mb.labels.tolist() == [-100, 3, 4, -100, -100, 6, 7, -100, -100, -100]
    # the piece of the long document: its last token predicts the next one (in the next micro-batch)
    assert pt.micro_batch(2).labels[-1] == ids[29]
    # deterministic, wrapping around
    for i in range(len(pt)):
        a, b = pt.micro_batch(i), pt.micro_batch(i + len(pt))
        assert a.input_ids.tolist() == b.input_ids.tolist() and a.labels.tolist() == b.labels.tolist()
    # max_seq_len still cuts sequences inside a window
    mb = PackedTokens(path, EOS, 10, 6).micro_batch(1)
    assert mb.seq_lens == [6, 1, 3] and mb.positions.tolist() == [0, 1, 2, 3, 4, 5, 0, 0, 1, 2]


def test_docs_packing_refusals_and_explicit_modes(tmp_path):
    path, ids, mask, ends = _packed_file(tmp_path, [5, 4, 7], [2, 1, 3])
    with pytest.raises(ValueError, match="packing"):
        PackedTokens(path, EOS, 8, 8, packing="sorted")
    # stream packing chosen for a masked file: today's windows, the mask on top
    pt = PackedTokens(path, EOS, 8, 8, packing="stream")
    assert pt.packing == "stream" and len(pt) == (len(ids) - 1) // 8
    mb = pt.micro_batch(0)
    assert mb.labels.tolist() == _reference_labels(ids, mask, ends, 0, 8) and mb.num_pad == 0
    os.remove(docs_path(path))
    with pytest.raises(ValueError, match="document ends"):
        PackedTokens(path, EOS, 8, 8)  # (auto: docs, for a masked file)
    np.save(docs_path(path), ends)
    np.zeros(3, dtype=np.uint8).tofile(mask_path(path))
    with pytest.raises(ValueError, match="loss mask"):
        PackedTokens(path, EOS, 8, 8)
    # a short file is one padded micro-batch
    short, ids, mask, ends = _packed_file(tmp_path, [3], [1], name="s.bin")
    mb = PackedTokens(short, EOS, 8, 8).micro_batch(0)
    assert mb.seq_lens == [3, 5] and mb.num_pad == 5 and mb.labels.tolist() == [2, -100] + [-100] * 6


def test_stream_packing_of_an_unmasked_file_is_unchanged(tmp_path):
    toks = np.array([5, 6, 0, 7, 8, 9, 0, 3, 4, 0, 1, 2, 0], dtype=np.uint32)
    p = str(tmp_path / "chat.bin")
    toks.tofile(p)
    np.save(docs_path(p), np.array([7, 10, 13], dtype=np.int64))
    pt = PackedTokens(p, 0, 11, 64)
    mb = pt.micro_batch(0)
    assert pt.packing == "stream" and len(pt) == 1 and mb.num_pad == 0
    assert mb.seq_lens == [7, 3, 1] and mb.positions.tolist() == [0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 0]
    assert mb.labels.tolist() == [6, 0, 7, 8, 9, 0, -100, 4, 0, -100, 2]
    # docs packing of the same unmasked file (asked for): whole documents, every next token a target
    pt = PackedTokens(p, 0, 11, 64, packing="docs")
    assert len(pt) == 2 and pt.micro_batch(0).seq_lens == [7, 3, 1] and pt.micro_batch(0).num_pad == 1
    assert pt.micro_batch(0).labels.tolist() == [6, 0, 7, 8, 9, 0, -100, 4, 0, -100, -100]
    assert pt.micro_batch(1).labels.tolist() == [2, 0, -100] + [-100] * 8


def test_later_epochs_visit_the_windows_in_a_seeded_order(tmp_path):
    """Docs packing over several passes: the first keeps the file's order, each later pass is a permutation of its
    own, seeded by (seed, pass); without a seed every pass is the file's order. Micro-batch i is a function of i."""
    path, *_ = _packed_file(tmp_path, [30] * 40, [10] * 40)
    plain = PackedTokens(path, EOS, 64, 64, packing="docs")
    shuffled = PackedTokens(path, EOS, 64, 64, packing="docs", seed=7)
    n = len(shuffled)
    assert n > 4
    first = [shuffled.window_index(i) for i in range(n)]
    assert first == list(range(n)) == [plain.window_index(i) for i in range(n)]
    passes = [[shuffled.window_index(e * n + i) for i in range(n)] for e in (1, 2)]
    assert all(sorted(p) == list(range(n)) for p in passes) and passes[0] != first and passes[0] != passes[1]
    assert [plain.window_index(n + i) for i in range(n)] == first
    again = PackedTokens(path, EOS, 64, 64, packing="docs", seed=7)
    assert [again.window_index(2 * n + i) for i in range(n)] == passes[1]  # (no earlier pass read first)
    a, b = shuffled.micro_batch(n + 3), plain.micro_batch(passes[0][3])
    assert np.array_equal(a.input_ids, b.input_ids) and np.array_equal(a.labels, b.labels)
