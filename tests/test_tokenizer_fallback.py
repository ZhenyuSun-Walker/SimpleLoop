"""The tokenizer a checkpoint gets without its custom code (IQuest-Coder-Loop's case), and what is fetched
from the Hub for it."""

from __future__ import annotations

import io
import json

import pytest

spm = pytest.importorskip("sentencepiece")

from simpleloop.utils.tokenizer import SentencePieceTokenizer  # noqa: E402

TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}{{ eos_token if close else '' }}")


def _checkpoint(tmp_path, template_in_config=True, jinja=None):
    """A directory with a tiny SentencePiece model and a tokenizer_config.json naming added tokens past its
    vocabulary: two special (turn markers) and one not."""
    model = io.BytesIO()
    text = ["the loop ends where it began", "hello world", "a looped model runs its layers again"] * 20
    spm.SentencePieceTrainer.train(sentence_iterator=iter(text), model_writer=model, vocab_size=40,
                                   model_type="unigram", hard_vocab_limit=False, minloglevel=2)
    (tmp_path / "tokenizer.model").write_bytes(model.getvalue())
    n = spm.SentencePieceProcessor(model_proto=model.getvalue()).get_piece_size()
    cfg = {"added_tokens_decoder": {str(n): {"content": "<|im_start|>", "special": True},
                                    str(n + 1): {"content": "<|im_end|>", "special": True},
                                    str(n + 2): {"content": "<tool>", "special": False}},
           "eos_token": "<|im_end|>", "bos_token": None}
    if template_in_config:
        cfg["chat_template"] = TEMPLATE
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(cfg))
    if jinja is not None:
        (tmp_path / "chat_template.jinja").write_text(jinja)
    return str(tmp_path), n


def test_decode_leaves_out_special_added_tokens_on_request(tmp_path):
    path, n = _checkpoint(tmp_path)
    tok = SentencePieceTokenizer(path)
    ids = tok.encode("hello world<tool>the loop<|im_end|>")
    assert ids[-1] == n + 1 and tok.eos_token_id == n + 1
    assert tok.decode(ids) == "hello world<tool>the loop<|im_end|>"
    assert tok.decode(ids, skip_special_tokens=True) == "hello world<tool>the loop"  # (<tool> is not special)


def test_chat_template_renders_as_transformers_does(tmp_path):
    path, n = _checkpoint(tmp_path)
    tok = SentencePieceTokenizer(path)
    msgs = [{"role": "user", "content": "hello world"}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, close=False)
    assert text == "<|im_start|>user\nhello world<|im_end|>\n<|im_start|>assistant\n"
    ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, close=False)
    assert ids == tok.encode(text) and ids[0] == n
    # the special tokens' strings are template variables, as transformers passes them
    assert tok.apply_chat_template(msgs, tokenize=False, close=True).endswith("<|im_end|>\n<|im_end|>")
    with pytest.raises(ValueError):
        tok.apply_chat_template(msgs, return_dict=True)


def test_chat_template_jinja_file_comes_first(tmp_path):
    path, _ = _checkpoint(tmp_path, template_in_config=False, jinja="{{ messages[0]['content'] }}!")
    tok = SentencePieceTokenizer(path)
    assert tok.chat_template == "{{ messages[0]['content'] }}!"
    assert tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False) == "hi!"
    (tmp_path / "chat_template.jinja").unlink()
    assert SentencePieceTokenizer(path).chat_template is None


def test_the_http_front_streams_and_renders_with_it(tmp_path):
    """The server's detokenizer asks for skip_special_tokens and its chat route for the template: with this
    tokenizer, the end-of-turn token no longer reaches the text and chat requests are served."""
    from simpleloop.entrypoints.http_server import _Detok

    path, _ = _checkpoint(tmp_path)
    tok = SentencePieceTokenizer(path)
    ids = tok.encode("hello world<|im_end|>")
    for skip, want in ((True, "hello world"), (False, "hello world<|im_end|>")):
        d = _Detok(tok, skip)
        assert "".join(d.push([i]) for i in ids) == want


def test_hub_downloads_fetch_chat_template_files(monkeypatch):
    """Some checkpoints keep their chat template only in chat_template.jinja (Inkling, TML, SenseNova)."""
    import huggingface_hub

    from simpleloop.utils.hf_config import resolve_model_path

    seen = {}
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **kw: seen.update(kw) or "/x")
    assert resolve_model_path("org/not-a-local-dir") == "/x"
    assert "*.jinja" in seen["allow_patterns"] and not any(p.endswith(".py") for p in seen["allow_patterns"])
