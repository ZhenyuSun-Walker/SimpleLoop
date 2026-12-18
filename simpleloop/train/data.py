"""Tokenized, packed training data.

Format: a flat ``uint32`` token file (``*.bin``, read with ``numpy.memmap``): documents one after the
other, each followed by the end-of-document token (``eos_id``), and next to it ``*.docs.npy``: the end
offset (exclusive) of every document. Documents are cut at these recorded ends only: the eos token may
also occur inside a document (a chat checkpoint's ``<|im_end|>`` ends every turn), and splitting there
would cut turns apart. A ``manifest.json`` records the sources, the token counts, the tokenizer and how
often the eos token occurs inside documents. (A ``*.bin`` without its ``*.docs.npy``, from an older
``prepare``, is cut at every eos token, with a warning.)

A loss mask may go with a token file: ``*.mask.bin``, one ``uint8`` per token, 1 where the token is a
target (the loss of predicting it from the previous token counts), 0 where it is not. A file without one
trains on every token.

``prepare`` tokenizes text sources (parquet / jsonl / jsonl.gz) into one ``<name>.bin`` per source;
``chat`` renders conversations (SFT data) through the checkpoint's chat template into ``<name>.bin`` with
its mask (only assistant responses are targets) and one document per conversation; ``mix`` cuts a
held-out tail off each source (``val_<name>.bin``) and interleaves the rest in blocks of whole
documents, in a seeded order, into ``train.bin`` (masks sliced alongside when a source has one):

    python -m simpleloop.train.data prepare --tokenizer MODEL_DIR --out DATA_DIR \\
        --source fineweb:'raw/fineweb/*.parquet':text --source code:'raw/code/*.json.gz':content
    python -m simpleloop.train.data chat --tokenizer MODEL_DIR --out DATA_DIR --source sft:'raw/sft/*.jsonl'
    python -m simpleloop.train.data mix --data DATA_DIR --val-tokens 2000000 --seed 0

``PackedTokens`` packs micro-batches of ``T`` tokens in one of two ways. ``stream`` (files without a
mask): micro-batch ``i`` is the tokens ``[i*T, i*T + T]`` of the stream (wrapping around at the end), so
a document may start in one micro-batch and end in the next. ``docs`` (files with a mask): whole
documents, greedily in file order, as many as fit in ``T`` tokens, the rest padded with eos tokens (one
extra sequence without labels); only a document longer than ``T`` is split. Either way the sequences are
the documents (and pieces of at most ``max_seq_len`` tokens of longer ones), each with positions from 0,
attending only within itself (packed varlen). The label of a token is the next token, except at a
document's last token and where the next token's mask is 0 (-100).
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import gzip
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass

import numpy as np


# ----------------------------------------------------------------------------- reading
@dataclass
class PackedMicroBatch:
    input_ids: np.ndarray  # [T] int64
    labels: np.ndarray  # [T] int64, -100: no loss
    positions: np.ndarray  # [T] int64
    seq_lens: list[int]
    num_pad: int = 0  # eos padding at the end (docs packing): the last sequence, no labels

    @property
    def num_label_tokens(self) -> int:
        return int((self.labels != -100).sum())


def split_sequences(ids: np.ndarray, eos_id: int, max_seq_len: int, ends: np.ndarray | None = None) -> list[int]:
    """Sequence lengths of a packed window: a sequence ends at every document end (``ends``: offsets in
    the window, exclusive; without them, after every end-of-document token), and none is longer than
    ``max_seq_len``."""
    if max_seq_len < 1:  # (0 would never shorten a piece: the loop below would not end)
        raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len}")
    if ends is None:
        ends = np.flatnonzero(ids == eos_id) + 1
    bounds = [0, *[int(e) for e in ends if 0 < e < len(ids)]]
    bounds.append(len(ids))
    lens = []
    for a, b in zip(bounds, bounds[1:]):
        n = b - a
        while n > max_seq_len:
            lens.append(max_seq_len)
            n -= max_seq_len
        if n:
            lens.append(n)
    return lens


def docs_path(bin_path: str) -> str:
    return bin_path[:-4] + ".docs.npy" if bin_path.endswith(".bin") else bin_path + ".docs.npy"


def mask_path(bin_path: str) -> str:
    """The loss mask of a token file: ``<stem>.mask.bin``, one ``uint8`` per token (1: a target)."""
    return bin_path[:-4] + ".mask.bin" if bin_path.endswith(".bin") else bin_path + ".mask.bin"


PACKINGS = ("auto", "stream", "docs")


class PackedTokens:
    """Micro-batches of ``tokens`` tokens from a packed token file (see the module docstring).

    ``packing``: ``"stream"``, ``"docs"`` or ``"auto"`` (``"docs"`` when the file has a loss mask, else
    ``"stream"``); ``self.packing`` is the one used. ``"docs"`` needs the file's document ends.

    ``seed`` (docs packing): every pass over the file after the first visits the windows in an order of its own,
    a permutation seeded by (seed, pass); the first pass keeps the file's order (``mix`` shuffled it already).
    None: every pass in the file's order. Micro-batch ``i`` stays a pure function of ``i``, so a resumed run reads
    what the uninterrupted one would have."""

    def __init__(self, path: str, eos_id: int, tokens: int, max_seq_len: int, packing: str = "auto",
                 seed: int | None = None):
        if int(tokens) < 1 or int(max_seq_len) < 1:
            raise ValueError(f"{path}: tokens per micro-batch ({tokens}) and max_seq_len ({max_seq_len}) must be >= 1")
        if packing not in PACKINGS:
            raise ValueError(f"{path}: packing {packing!r}: expected one of {', '.join(PACKINGS)}")
        self.path = path
        self.seed = None if seed is None else int(seed)
        self._orders: dict[int, np.ndarray] = {}
        self.data = np.memmap(path, dtype=np.uint32, mode="r")
        self.eos_id, self.tokens, self.max_seq_len = int(eos_id), int(tokens), int(max_seq_len)
        mp, self.mask = mask_path(path), None
        if os.path.exists(mp):
            if os.path.getsize(mp) != len(self.data):
                raise ValueError(f"{path}: its loss mask {os.path.basename(mp)} has {os.path.getsize(mp)} entries "
                                 f"for {len(self.data)} tokens")
            self.mask = np.memmap(mp, dtype=np.uint8, mode="r")
        self.packing = ("docs" if self.mask is not None else "stream") if packing == "auto" else packing
        dp = docs_path(path)
        self.ends = np.load(dp, mmap_mode="r") if os.path.exists(dp) else None
        if self.packing == "docs":
            if self.ends is None:
                raise ValueError(f"{path}: docs packing needs the document ends ({os.path.basename(dp)}); prepare "
                                 "the data again, or use stream packing")
            self._pack_documents()
            return
        if len(self.data) < tokens + 2:
            raise ValueError(f"{path}: {len(self.data)} tokens, fewer than one micro-batch of {tokens}")
        if self.ends is None:
            logging.getLogger(__name__).warning("%s has no %s: documents are cut at every eos token (%d), also "
                                                "inside documents", path, os.path.basename(dp), self.eos_id)

    def _pack_documents(self) -> None:
        """The windows of docs packing: contiguous ranges ``[start, end)`` of the file (greedy in file order,
        so the documents of a window are consecutive), each at most ``tokens`` long and ending at a document
        end, except the full pieces of a document longer than ``tokens``: that document is cut into pieces
        of ``tokens``, and its remainder starts the next window."""
        n, t = len(self.data), self.tokens
        ends = np.asarray(self.ends, dtype=np.int64)
        if len(ends) and (ends[0] < 1 or ends[-1] > n or np.any(np.diff(ends) <= 0)):
            raise ValueError(f"{self.path}: its document ends are not increasing offsets in 1..{n}")
        if not len(ends) or ends[-1] < n:  # (tokens after the last recorded end: one more document)
            ends = np.append(ends, n)
        self.ends = ends
        starts, stops, split = [], [], 0
        ws = prev = 0  # the open window starts at ws; the documents up to prev are in it
        for e in ends.tolist():
            if e - ws > t:  # this document does not fit: close the window before it
                if prev > ws:
                    starts.append(ws)
                    stops.append(prev)
                    ws = prev
                if e - ws > t:  # longer than a window by itself
                    split += 1
                    while e - ws > t:
                        starts.append(ws)
                        stops.append(ws + t)
                        ws += t
            prev = e
        if prev > ws:
            starts.append(ws)
            stops.append(prev)
        self.windows = np.stack([np.asarray(starts, dtype=np.int64), np.asarray(stops, dtype=np.int64)], axis=1)
        self.num_split = split
        if split:
            logging.getLogger(__name__).warning("%s: %d documents are longer than a micro-batch (%d tokens) and are "
                                                "split over consecutive micro-batches", self.path, split, t)

    def __len__(self) -> int:
        """Micro-batches in one pass over the file."""
        if self.packing == "docs":
            return len(self.windows)
        return (len(self.data) - 1) // self.tokens

    def micro_batch(self, index: int) -> PackedMicroBatch:
        if self.packing == "docs":
            return self._docs_micro_batch(index)
        t = self.tokens
        start = (index % len(self)) * t
        window = np.asarray(self.data[start : start + t + 1], dtype=np.int64)
        ids, nxt = window[:-1], window[1:]
        if self.ends is None:
            labels = np.where(ids == self.eos_id, -100, nxt)
            lens = split_sequences(ids, self.eos_id, self.max_seq_len)
        else:
            lo, hi = np.searchsorted(self.ends, [start + 1, start + t], side="left")
            ends = np.asarray(self.ends[lo : hi + 1], dtype=np.int64) - start  # (in the window, 1..t)
            ends = ends[(ends > 0) & (ends <= t)]
            labels = nxt.copy()
            labels[ends - 1] = -100  # a document's last token predicts nothing
            lens = split_sequences(ids, self.eos_id, self.max_seq_len, ends)
        if self.mask is not None:  # (stream packing chosen for a masked file)
            labels[np.asarray(self.mask[start + 1 : start + t + 1]) == 0] = -100
        positions = np.concatenate([np.arange(n, dtype=np.int64) for n in lens])
        return PackedMicroBatch(ids, labels, positions, lens)

    def window_index(self, index: int) -> int:
        """The window micro-batch ``index`` reads (docs packing): see ``seed`` in the class docstring."""
        n = len(self.windows)
        epoch, i = divmod(int(index), n)
        if self.seed is None or epoch == 0:
            return i
        order = self._orders.get(epoch)
        if order is None:
            order = self._orders[epoch] = np.random.default_rng([self.seed, epoch]).permutation(n)
            for e in [e for e in self._orders if e < epoch - 1]:  # (one pass at a time is read)
                del self._orders[e]
        return int(order[i])

    def _docs_micro_batch(self, index: int) -> PackedMicroBatch:
        a, b = (int(x) for x in self.windows[self.window_index(index)])
        n, pad = b - a, self.tokens - (b - a)
        # one token past the window: the label of its last token when the window cuts a long document
        window = np.asarray(self.data[a : b + 1], dtype=np.int64)
        ids = window[:n]
        labels = np.full(n, -100, dtype=np.int64)
        labels[: len(window) - 1] = window[1:]
        if self.mask is not None:
            m = np.asarray(self.mask[a + 1 : b + 1]) == 0
            labels[: len(m)][m] = -100
        lo, hi = np.searchsorted(self.ends, [a + 1, b], side="left")
        ends = self.ends[lo : hi + 1] - a
        ends = ends[(ends > 0) & (ends <= n)]
        labels[ends - 1] = -100  # a document's last token predicts nothing
        lens = split_sequences(ids, self.eos_id, self.max_seq_len, ends)
        if pad:
            ids = np.concatenate([ids, np.full(pad, self.eos_id, dtype=np.int64)])
            labels = np.concatenate([labels, np.full(pad, -100, dtype=np.int64)])
            lens.append(pad)
        positions = np.concatenate([np.arange(k, dtype=np.int64) for k in lens])
        return PackedMicroBatch(ids, labels, positions, lens, pad)


def read_manifest(data_path: str) -> dict:
    """The manifest of a data directory (or of the directory holding a ``*.bin`` file)."""
    d = data_path if os.path.isdir(data_path) else os.path.dirname(data_path)
    p = os.path.join(d, "manifest.json")
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        return json.load(f)


# files that fix what a token id means (normalisation and pre-tokenisation change only how text is cut)
TOKENIZER_FILES = ("tokenizer.json", "tokenizer.model", "vocab.json", "merges.txt", "vocab.txt", "added_tokens.json")


def tokenizer_fingerprint(model_dir: str) -> dict[str, str]:
    """{file: sha256} of the files of ``model_dir`` that define its token ids (``TOKENIZER_FILES``): of
    ``tokenizer.json`` its model (vocabulary, merges) and its added tokens with their ids, of the others their
    bytes; {} when it has none. Equal contents in different places give equal fingerprints."""
    out = {}
    for fn in TOKENIZER_FILES:
        p = os.path.join(model_dir, fn)
        if not os.path.isfile(p):
            continue
        if fn == "tokenizer.json":
            with open(p, encoding="utf-8") as f:
                tj = json.load(f)
            added = sorted((int(t["id"]), str(t["content"])) for t in tj.get("added_tokens") or [])
            blob = json.dumps({"model": tj.get("model"), "added_tokens": added}, sort_keys=True).encode()
        else:
            with open(p, "rb") as f:
                blob = f.read()
        out[fn] = hashlib.sha256(blob).hexdigest()
    return out


def tokenizer_mismatch(a: dict, b: dict) -> str | None:
    """Why two ``tokenizer_fingerprint``s may not give the same token ids (None: they do): a file both have
    differs, or they have no file in common to compare."""
    common = sorted(set(a) & set(b))
    if not common:
        return f"no tokenizer file to compare (one has {sorted(a) or 'none'}, the other {sorted(b) or 'none'})"
    diff = [fn for fn in common if a[fn] != b[fn]]
    return f"their {', '.join(diff)} differ" if diff else None


# ------------------------------------------------------------------------- preparation
def _iter_docs(path: str, field: str, batch: int = 1024):
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        for rb in pf.iter_batches(batch_size=batch, columns=[field]):
            yield [x for x in rb.column(0).to_pylist() if x]
        return
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        buf = []
        for line in f:
            text = json.loads(line).get(field)
            if text:
                buf.append(text)
            if len(buf) == batch:
                yield buf
                buf = []
        if buf:
            yield buf


def _iter_records(path: str, field: str | None, batch: int = 1024):
    """The records (dicts) of a parquet / jsonl / jsonl.gz file, in batches: of a parquet file only the column
    ``field`` (and ``tools``) when a field is named."""
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        names = pf.schema_arrow.names
        cols = None if field is None else [field] + (["tools"] if "tools" in names and field != "tools" else [])
        for rb in pf.iter_batches(batch_size=batch, columns=cols):
            yield rb.to_pylist()
        return
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        buf = []
        for line in f:
            if line.strip():
                buf.append(json.loads(line))
            if len(buf) == batch:
                yield buf
                buf = []
        if buf:
            yield buf


def _eos_id(model_dir: str, token_to_id) -> int:
    """The end-of-document id: ``tokenizer_config.json``'s eos token (``token_to_id``: its id, None when the
    tokenizer has no such token), else ``config.json``'s ``eos_token_id`` (the first of a list)."""
    cfg = {}
    p = os.path.join(model_dir, "tokenizer_config.json")
    if os.path.exists(p):
        with open(p) as f:
            cfg = json.load(f)
    eos = cfg.get("eos_token")
    eos = eos.get("content") if isinstance(eos, dict) else eos
    eos_id = token_to_id(eos) if eos else None
    if eos_id is None:  # base checkpoints name the document separator in config.json
        with open(os.path.join(model_dir, "config.json")) as f:
            eos_id = json.load(f).get("eos_token_id")
        eos_id = eos_id[0] if isinstance(eos_id, list) else eos_id
    return int(eos_id)


def _tokenizer(model_dir: str):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    return tok, _eos_id(model_dir, tok.token_to_id)


def _check_source_name(name: str) -> None:
    """A source name becomes ``<out>/<name>.bin``: refuse one that ``mix`` writes over (``train``,
    ``val_*``) or that leaves the directory."""
    if not name or name in (".", "..") or "/" in name or os.sep in name:
        raise ValueError(f"source name {name!r}: a plain file name is needed")
    if name == "train" or name.startswith("val_"):
        raise ValueError(f"source name {name!r}: mix writes train.bin and val_<source>.bin into the same "
                         "directory; choose another name")


def _open_manifest(out: str, tokenizer_dir: str, names: set[str], fingerprint: dict, eos_id: int) -> dict:
    """The manifest of ``out``, about to get the sources ``names`` (created with ``out`` when there is none):
    refuses a directory holding other sources tokenized with another tokenizer, before anything is written."""
    manifest = read_manifest(out) or {"sources": {}}
    # sources already in the directory and not prepared again here are mixed with these: their ids must mean the same
    for name, src in manifest["sources"].items():
        if name in names:
            continue
        if "tokenizer_fingerprint" in src:
            why = tokenizer_mismatch(src["tokenizer_fingerprint"], fingerprint)
            why = why or (f"eos id {src.get('eos_id')} != {eos_id}" if src.get("eos_id", eos_id) != eos_id else None)
        else:  # (an older prepare recorded only the tokenizer's path)
            same = (os.path.abspath(manifest.get("tokenizer", "")) == os.path.abspath(tokenizer_dir)
                    and manifest.get("eos_id") == eos_id)
            why = None if same else (f"it was prepared with {manifest.get('tokenizer')!r} "
                                     f"(eos id {manifest.get('eos_id')})")
        if why:
            raise ValueError(f"{out} holds source {name!r} tokenized with another tokenizer ({why}): mix would merge "
                             f"ids that mean different tokens; prepare every source with {tokenizer_dir} (or use "
                             "another directory)")
    os.makedirs(out, exist_ok=True)
    manifest.update(tokenizer=os.path.abspath(tokenizer_dir), eos_id=eos_id, tokenizer_fingerprint=fingerprint)
    return manifest


def _write_manifest(out: str, manifest: dict) -> None:
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)


def _source_files(name: str, pattern: str) -> list[str]:
    """The files of a source, sorted; refuses a pattern that matches nothing, and parquet files without pyarrow."""
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"source {name}: nothing matches {pattern}")
    if any(fp.endswith(".parquet") for fp in files):
        try:
            import pyarrow.parquet  # noqa: F401
        except ImportError:
            raise ImportError(f"source {name}: reading .parquet files needs pyarrow (pip install pyarrow, or the "
                              "[train] extra)") from None
    return files


def _drop_stale_mask(path: str) -> None:
    """Remove the loss mask an earlier run left next to a token file written now without one: ``PackedTokens``
    and ``mix`` would take it for this file's."""
    if os.path.exists(mask_path(path)):
        os.remove(mask_path(path))


def prepare(tokenizer_dir: str, out: str, sources: list[str], max_docs: int | None = None) -> dict:
    """Tokenize each ``name:glob:field`` source into ``<out>/<name>.bin``."""
    specs = []
    for spec in sources:
        if spec.count(":") < 2:
            raise ValueError(f"source {spec!r}: expected name:glob:field")
        specs.append(spec.split(":", 2))
        _check_source_name(specs[-1][0])
    tok, eos_id = _tokenizer(tokenizer_dir)
    fingerprint = tokenizer_fingerprint(tokenizer_dir)
    manifest = _open_manifest(out, tokenizer_dir, {n for n, _, _ in specs}, fingerprint, eos_id)
    for name, pattern, field in specs:
        files = _source_files(name, pattern)
        path = os.path.join(out, f"{name}.bin")
        n_tok = n_doc = n_inner = 0
        ends = []
        t0 = time.time()
        with open(path, "wb") as f:
            for fp in files:
                for docs in _iter_docs(fp, field):
                    if max_docs is not None:
                        docs = docs[: max(max_docs - n_doc, 0)]
                    if not docs:
                        break
                    enc = tok.encode_batch_fast(docs, add_special_tokens=False)
                    eos = np.array([eos_id], dtype=np.uint32)
                    parts = [np.asarray(e.ids, dtype=np.uint32) for e in enc]
                    n_inner += sum(int((a == eos_id).sum()) for a in parts)
                    ends.append(n_tok + np.cumsum([len(a) + 1 for a in parts], dtype=np.int64))
                    arr = np.concatenate([a for x in parts for a in (x, eos)])
                    arr.tofile(f)
                    n_tok += len(arr)
                    n_doc += len(docs)
                print(f"[prepare] {name}: {fp} done, {n_doc} docs, {n_tok} tokens, {time.time() - t0:.0f}s", flush=True)
        np.save(docs_path(path), np.concatenate(ends) if ends else np.zeros(0, dtype=np.int64))
        _drop_stale_mask(path)
        if n_inner:
            logging.getLogger(__name__).warning("%s: the eos token %d occurs %d times inside documents (chat turns?); "
                                                "documents are cut only at their recorded ends", name, eos_id, n_inner)
        manifest["sources"][name] = {"files": [os.path.abspath(p) for p in files], "field": field, "docs": n_doc,
                                     "tokens": n_tok, "bin": os.path.abspath(path), "docs_npy": docs_path(path),
                                     "eos_inside_documents": n_inner, "eos_id": eos_id,
                                     "tokenizer_fingerprint": fingerprint}
    _write_manifest(out, manifest)
    return manifest


# ------------------------------------------------------------------- chat (SFT) data
TRAIN_ON = ("all", "last")
# ShareGPT speakers -> chat roles (another speaker: the conversation is skipped as "unknown_role")
SHAREGPT_ROLES = {"system": "system", "human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant",
                  "chatgpt": "assistant", "model": "assistant", "bing": "assistant", "bard": "assistant",
                  "tool": "tool", "observation": "tool"}
COMPLETION_KEYS = ("completion", "response", "output")  # (with ``prompt``: a two- or three-message conversation)
# arguments of apply_chat_template that prepare_chat sets itself (the HTTP server refuses them in chat_template_kwargs)
RESERVED_TEMPLATE_KWARGS = ("tokenize", "return_dict", "return_tensors", "chat_template", "add_generation_prompt",
                            "conversation")


def _messages(conv):
    """``(messages, weights)`` of a list of OpenAI (``role`` / ``content``) or ShareGPT (``from`` / ``value``)
    messages, or the reason it is not a conversation (a str). ``weight`` (0 or 1) is taken out of every
    message (None: not given). Keys holding None are dropped, but ``content``: parquet gives every row every
    key of its struct, and a template would see keys the record does not have."""
    if not isinstance(conv, list) or not conv or not all(isinstance(m, dict) for m in conv):
        return "not_a_conversation"
    msgs, weights = [], []
    for m in conv:
        m = {k: v for k, v in m.items() if v is not None or k == "content"}
        w = m.pop("weight", None)
        if w is not None and not (isinstance(w, (int, float)) and w in (0, 1)):
            return "bad_weight"
        if "role" not in m and "from" in m:
            role = SHAREGPT_ROLES.get(str(m.pop("from")).lower())
            if role is None:
                return "unknown_role"
            m = {"role": role, "content": m.pop("value", None), **m}
        if not isinstance(m.get("role"), str):
            return "not_a_conversation"
        msgs.append(m)
        weights.append(None if w is None else int(w))
    return msgs, weights


def _conversation(rec, field: str | None):
    """``(messages, weights, tools)`` of a record, or the reason it is not a conversation (a str). The
    messages: ``record[field]`` when a field is named, else ``messages`` or ``conversations`` (OpenAI or
    ShareGPT messages, told apart by their keys), else ``prompt`` + ``completion`` / ``response`` /
    ``output`` (and ``system``): strings, or lists of messages (the assistant messages of a prompt list are
    not trained). ``tools`` (OpenAI's record-level tool list) goes to the template."""
    if not isinstance(rec, dict):
        return "not_a_conversation"
    tools = rec.get("tools") if isinstance(rec.get("tools"), list) and rec.get("tools") else None
    key = field if field is not None else next((k for k in ("messages", "conversations") if rec.get(k) is not None),
                                               None)
    if key is not None:
        got = _messages(rec.get(key))
        return got if isinstance(got, str) else (*got, tools)
    completion = next((rec[k] for k in COMPLETION_KEYS if rec.get(k) is not None), None)
    if rec.get("prompt") is None or completion is None:
        return "not_a_conversation"
    msgs, weights = ([{"role": "system", "content": rec["system"]}], [None]) if rec.get("system") else ([], [])
    for part, is_prompt in ((rec["prompt"], True), (completion, False)):
        if isinstance(part, str):
            msgs.append({"role": "user" if is_prompt else "assistant", "content": part})
            weights.append(None)
            continue
        got = _messages(part)
        if isinstance(got, str):
            return got
        msgs += got[0]
        weights += [0 if is_prompt and m["role"] == "assistant" else w for m, w in zip(*got)]
    return msgs, weights, tools


def _trained_turns(messages: list[dict], weights: list, train_on: str) -> list[int]:
    """The assistant messages that carry loss: every one (``train_on="all"``) or the last one (``"last"``),
    but not one of weight 0, nor one at position 0 (it has no prompt)."""
    turns = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    if train_on == "last":
        turns = turns[-1:]
    return [i for i in turns if i > 0 and weights[i] != 0]


def _is_prefix(a: list[int], b: list[int]) -> bool:
    return len(a) <= len(b) and b[: len(a)] == a


def _count(d: dict, key: str, n: int = 1) -> None:
    d[key] = d.get(key, 0) + n


def _chat_documents(render, messages: list[dict], turns: list[int], st: dict) -> list[tuple[list[int], np.ndarray]]:
    """The documents of one conversation, each with its mask, by token prefixes (whatever the tokenizer and
    template): for a trained turn ``i``, ``P = render(messages[:i], generation prompt)`` and
    ``S = render(messages[:i+1])``; its targets are ``S[len(P):]`` (the response, its end-of-turn token and
    what the template puts after it). When ``P`` is a prefix of ``S`` and ``S`` one of the whole conversation
    ``F`` for every trained turn, ``F`` is the one document. Else (a template that rewrites history, e.g. drops
    earlier reasoning) every trained turn is a document ``S`` of its own, trained on its last turn only; a
    turn whose ``P`` is not a prefix of ``S`` is skipped. Counts fallbacks and skipped turns in ``st``."""
    full = render(messages, False)
    spans = [(render(messages[:i], True), full if i + 1 == len(messages) else render(messages[: i + 1], False))
             for i in turns]
    if all(_is_prefix(p, s) and _is_prefix(s, full) for p, s in spans):
        mask = np.zeros(len(full), dtype=np.uint8)
        for p, s in spans:
            if len(s) == len(p):
                _count(st["skipped_turns"], "empty_response")
            mask[len(p) : len(s)] = 1
        return [(full, mask)] if mask.any() else []
    st["fallback_conversations"] += 1
    docs = []
    for p, s in spans:
        if not _is_prefix(p, s):
            _count(st["skipped_turns"], "prompt_not_prefix")
        elif len(s) == len(p):
            _count(st["skipped_turns"], "empty_response")
        else:
            mask = np.zeros(len(s), dtype=np.uint8)
            mask[len(p) :] = 1
            docs.append((s, mask))
    return docs


def _record_documents(tok, rec, field: str | None, train_on: str, extra: dict, st: dict) -> list:
    """The documents (ids, mask) of one record (see ``_conversation``, ``_chat_documents``); counts in ``st``
    why it gives none. Raises what the template raises."""
    conv = _conversation(rec, field)
    if isinstance(conv, str):
        _count(st["skipped_conversations"], conv)
        return []
    messages, weights, tools = conv
    turns = _trained_turns(messages, weights, train_on)
    if not turns:
        _count(st["skipped_conversations"], "no_trained_turn")
        return []
    kw = {**extra, "tools": tools} if tools else extra

    def render(msgs: list[dict], generation_prompt: bool) -> list[int]:  # (as the HTTP server renders a chat request)
        return list(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=generation_prompt,
                                            return_dict=False, **kw))

    docs = _chat_documents(render, messages, turns, st)
    if not docs:
        _count(st["skipped_conversations"], "no_trained_tokens")
    return docs


def _token_lookup(tok):
    """token -> id (None: the tokenizer has no such token) of a ``load_tokenizer`` tokenizer."""
    if hasattr(tok, "get_vocab"):
        return tok.get_vocab().get

    def lookup(s: str) -> int | None:  # (SentencePieceTokenizer: its added tokens, else its pieces)
        if s in tok.added:
            return tok.added[s]
        i = tok.sp.piece_to_id(s)
        return None if i == tok.sp.unk_id() else i

    return lookup


def prepare_chat(tokenizer_dir: str, out: str, sources: list[str], *, train_on: str = "all",
                 max_tokens: int | None = None, chat_template: str | None = None,
                 template_kwargs: dict | None = None, max_docs: int | None = None) -> dict:
    """Render each ``name:glob[:field]`` source of conversations through the chat template into
    ``<out>/<name>.bin``, its document ends ``<name>.docs.npy`` and its loss mask ``<name>.mask.bin``: 1 on
    the tokens of the trained assistant responses (``_chat_documents``), 0 elsewhere and on the
    end-of-document token that follows every document.

    Records: see ``_conversation``; an assistant message of ``"weight": 0`` is not trained, and
    ``train_on="last"`` trains only the last assistant message. The template: the checkpoint's, rendered
    as the HTTP server renders chat requests, or the jinja file ``chat_template``; ``template_kwargs``
    (e.g. ``{"enable_thinking": False}``) are passed to it. ``max_tokens``: a document of more tokens (with
    its end-of-document token) is dropped. ``max_docs``: conversations read per source. The manifest
    records, per source, what ``prepare`` records and how many conversations were read, documents written,
    tokens trained, conversations fell back to one document per turn, conversations and turns were skipped
    (by reason) and documents dropped by ``max_tokens``."""
    if train_on not in TRAIN_ON:
        raise ValueError(f"train_on {train_on!r}: expected one of {', '.join(TRAIN_ON)}")
    if max_tokens is not None and max_tokens < 2:
        raise ValueError(f"max_tokens ({max_tokens}) must be >= 2 (a token and the end-of-document token)")
    if template_kwargs is not None and not isinstance(template_kwargs, dict):
        raise ValueError(f"template_kwargs must be a dict (a JSON object), got {template_kwargs!r}")
    kwargs = dict(template_kwargs or {})
    if set(kwargs) & set(RESERVED_TEMPLATE_KWARGS):
        raise ValueError(f"template_kwargs must not set {sorted(set(kwargs) & set(RESERVED_TEMPLATE_KWARGS))[0]!r}: "
                         "prepare_chat sets it")
    specs = []
    for spec in sources:
        if spec.count(":") < 1:
            raise ValueError(f"source {spec!r}: expected name:glob[:field]")
        name, pattern, *field = spec.split(":", 2)
        _check_source_name(name)
        specs.append((name, pattern, field[0] if field and field[0] else None))
    template = None
    if chat_template is not None:
        with open(chat_template, encoding="utf-8") as f:
            template = f.read()
    from simpleloop.utils.tokenizer import load_tokenizer

    tok = load_tokenizer(tokenizer_dir)
    used = template or getattr(tok, "chat_template", None)
    if not used:
        raise ValueError(f"the tokenizer in {tokenizer_dir} has no chat template: give one (--chat-template FILE)")
    extra = {**kwargs, "chat_template": template} if template else kwargs
    eos_id = _eos_id(tokenizer_dir, _token_lookup(tok))
    fingerprint = tokenizer_fingerprint(tokenizer_dir)
    manifest = _open_manifest(out, tokenizer_dir, {n for n, _, _ in specs}, fingerprint, eos_id)
    for name, pattern, field in specs:
        files = _source_files(name, pattern)
        path = os.path.join(out, f"{name}.bin")
        st = {"conversations": 0, "docs": 0, "tokens": 0, "trained_tokens": 0, "fallback_conversations": 0,
              "skipped_conversations": {}, "skipped_turns": {}, "dropped_max_tokens": 0}
        eos, zero = np.array([eos_id], dtype=np.uint32), np.zeros(1, dtype=np.uint8)
        n_inner, ends, t0 = 0, [], time.time()
        with open(path, "wb") as f, open(mask_path(path), "wb") as fm:
            for fp in files:
                for recs in _iter_records(fp, field):
                    if max_docs is not None:
                        recs = recs[: max(max_docs - st["conversations"], 0)]
                    if not recs:
                        break
                    ids_parts, mask_parts, pos = [], [], st["tokens"]
                    for rec in recs:
                        st["conversations"] += 1
                        try:
                            docs = _record_documents(tok, rec, field, train_on, extra, st)
                        except Exception as e:  # noqa: BLE001 - a template that rejects the conversation
                            if "template_error" not in st["skipped_conversations"]:
                                logging.getLogger(__name__).warning(
                                    "%s: the chat template rejected a conversation (%s: %s); such conversations are "
                                    "skipped (counted in the manifest)", name, type(e).__name__, e)
                            _count(st["skipped_conversations"], "template_error")
                            continue
                        for ids, mask in docs:
                            if max_tokens is not None and len(ids) + 1 > max_tokens:
                                st["dropped_max_tokens"] += 1
                                continue
                            a = np.asarray(ids, dtype=np.uint32)
                            ids_parts += [a, eos]
                            mask_parts += [mask, zero]  # (the end-of-document token is never a target)
                            n_inner += int((a == eos_id).sum())
                            st["trained_tokens"] += int(mask.sum())
                            st["docs"] += 1
                            pos += len(a) + 1
                            ends.append(pos)
                    if ids_parts:
                        np.concatenate(ids_parts).tofile(f)
                        np.concatenate(mask_parts).tofile(fm)
                    st["tokens"] = pos
                print(f"[chat] {name}: {fp} done, {st['conversations']} conversations, {st['docs']} docs, "
                      f"{st['tokens']} tokens ({st['trained_tokens']} trained), {time.time() - t0:.0f}s", flush=True)
        np.save(docs_path(path), np.asarray(ends, dtype=np.int64))
        if st["conversations"] and st["skipped_conversations"].get("not_a_conversation") == st["conversations"]:
            expected = (f"{field!r}: a list of messages" if field else "messages / conversations: a list of messages, "
                        "or prompt + completion / response / output; or name the field: name:glob:field")
            raise ValueError(f"source {name}: no record of {pattern} is a conversation (expected {expected})")
        if st["skipped_turns"].get("prompt_not_prefix"):
            # (seen with thinking templates whose generation prompt opens the reasoning block, "...<think>\n": a
            # response without reasoning renders "<think>\n\n</think>", and BPE merges the two newlines)
            logging.getLogger(__name__).warning(
                "%s: %d turns skipped: the generation prompt is not a token prefix of the rendered turn. A thinking "
                "template whose generation prompt ends inside the reasoning block merges tokens across it when a "
                "message has no reasoning: give the reasoning (reasoning_content) or pass template_kwargs "
                '{"enable_thinking": false}', name, st["skipped_turns"]["prompt_not_prefix"])
        print(f"[chat] {name}: {st['conversations']} conversations -> {st['docs']} documents, {st['tokens']} tokens, "
              f"{st['trained_tokens']} trained; {st['fallback_conversations']} conversations fell back to one "
              f"document per turn; skipped: conversations {st['skipped_conversations'] or 'none'}, turns "
              f"{st['skipped_turns'] or 'none'}; {st['dropped_max_tokens']} documents over max_tokens dropped",
              flush=True)
        manifest["sources"][name] = {
            "files": [os.path.abspath(p) for p in files], "field": field, "format": "chat", **st,
            "bin": os.path.abspath(path), "docs_npy": docs_path(path),
            "loss_mask": os.path.abspath(mask_path(path)),
            "eos_inside_documents": n_inner, "eos_id": eos_id, "tokenizer_fingerprint": fingerprint,
            "train_on": train_on, "max_tokens": max_tokens,
            "template": os.path.basename(chat_template) if chat_template is not None else "checkpoint",
            "template_sha256": hashlib.sha256((used if isinstance(used, str) else json.dumps(used, sort_keys=True))
                                              .encode()).hexdigest(),
            "template_kwargs": kwargs}
    _write_manifest(out, manifest)
    return manifest


def _doc_ends(src: dict, data: np.ndarray, eos_id: int) -> np.ndarray:
    """A source's document ends: its ``.docs.npy``, else (an older ``prepare``) after every eos token."""
    dp = src.get("docs_npy") or docs_path(src["bin"])
    if os.path.exists(dp):
        return np.load(dp)
    logging.getLogger(__name__).warning("%s has no document ends: cut at every eos token", src["bin"])
    return np.flatnonzero(np.asarray(data) == eos_id).astype(np.int64) + 1


def _doc_boundary(ends: np.ndarray, pos: int, n: int) -> int:
    """First document start at or after ``pos`` (0 or a document end), else ``n``."""
    if pos <= 0:
        return 0
    i = int(np.searchsorted(ends, pos, side="left"))
    return int(ends[i]) if i < len(ends) else n


def _write_ends(path: str, ends: np.ndarray) -> None:
    np.save(docs_path(path), np.asarray(ends, dtype=np.int64))


def _source_mask(src: dict) -> str | None:
    """A source's loss mask: the manifest's ``loss_mask``, else ``<stem>.mask.bin`` next to its tokens when there
    is one (as ``PackedTokens`` finds it); None: every token is a target."""
    if src.get("loss_mask"):
        return src["loss_mask"]
    return mask_path(src["bin"]) if os.path.exists(mask_path(src["bin"])) else None


def mix(data_dir: str, val_tokens: int, seed: int = 0, block: int = 1 << 16,
        take: dict[str, int] | None = None) -> dict:
    """Hold out the last ``val_tokens`` of each source (``val_<name>.bin``, cut at a document
    start), and interleave the rest (or ``take[name]`` tokens of it) in blocks of about ``block``
    tokens of whole documents, in a seeded random order, into ``train.bin``; each with its document
    ends (``*.docs.npy``). When a source has a loss mask, ``train.mask.bin`` and ``val_<name>.mask.bin``
    are cut exactly like the tokens, a source without one giving ones (every token a target); without a
    masked source no mask is written (and one an earlier mix left is removed)."""
    if block < 1 or val_tokens < 0 or any(v < 0 for v in (take or {}).values()):
        # (block 0 never advances past a document end: the block list would grow without end)
        raise ValueError(f"mix: block ({block}) must be >= 1, val_tokens ({val_tokens}) and take ({take}) >= 0")
    manifest = read_manifest(data_dir)
    eos_id = manifest["eos_id"]
    # sources tokenized with different tokenizers must not be interleaved (prepare refuses to add such a source;
    # a manifest edited by hand, or from an older prepare that did not check, may still hold one)
    prints = {n: s["tokenizer_fingerprint"] for n, s in manifest["sources"].items() if "tokenizer_fingerprint" in s}
    eos_ids = {n: s.get("eos_id", eos_id) for n, s in manifest["sources"].items()}
    first = next(iter(prints), None)
    for name in prints:
        why = tokenizer_mismatch(prints[first], prints[name]) or (
            f"eos ids {eos_ids[first]} and {eos_ids[name]}" if eos_ids[first] != eos_ids[name] else None)
        if why:
            raise ValueError(f"sources {first!r} and {name!r} were tokenized with different tokenizers ({why}): "
                             "prepare them with one tokenizer")
    # what this writes must not be what it reads: a source named val_<x> or train (an older prepare took
    # them) would be overwritten while it is read, and its tokens would reach both sides of the split
    outputs = {os.path.realpath(os.path.join(data_dir, "train.bin"))}
    outputs |= {os.path.realpath(os.path.join(data_dir, f"val_{name}.bin")) for name in manifest["sources"]}
    outputs |= {docs_path(p) for p in list(outputs)} | {mask_path(p) for p in outputs}
    mask_files = {name: _source_mask(src) for name, src in manifest["sources"].items()}
    for name, src in manifest["sources"].items():
        b = os.path.realpath(src["bin"])
        ins = {b, docs_path(b)} | ({os.path.realpath(src["docs_npy"])} if src.get("docs_npy") else set())
        ins |= {os.path.realpath(mask_files[name])} if mask_files[name] else set()
        if ins & outputs:
            raise ValueError(f"source {name!r} ({src['bin']}) is a file mix writes ({sorted(ins & outputs)[0]}): "
                             "prepare it again under another name")
    rng = np.random.default_rng(seed)
    blocks = []  # (source, start, end)
    stats, srcs, src_ends, masks = {}, {}, {}, {}
    for name, src in sorted(manifest["sources"].items()):  # (read and checked before anything is written)
        data = srcs[name] = np.memmap(src["bin"], dtype=np.uint32, mode="r")
        ends = src_ends[name] = _doc_ends(src, data, eos_id)
        # increasing ends inside the data: every block below then ends past its start
        if len(ends) and (ends[0] < 1 or ends[-1] > len(data) or np.any(np.diff(ends) <= 0)):
            raise ValueError(f"source {name!r}: its document ends are not increasing offsets in 1..{len(data)}")
        if mask_files[name]:
            if not os.path.exists(mask_files[name]) or os.path.getsize(mask_files[name]) != len(data):
                raise ValueError(f"source {name!r}: its loss mask {mask_files[name]} is missing or does not have one "
                                 f"entry per token ({len(data)})")
            masks[name] = np.memmap(mask_files[name], dtype=np.uint8, mode="r")

    def mask_of(name: str, a: int, b: int) -> np.ndarray:  # (a source without a mask: every token a target)
        return np.asarray(masks[name][a:b]) if name in masks else np.ones(b - a, dtype=np.uint8)

    for name in sorted(srcs):
        data, ends = srcs[name], src_ends[name]
        n = len(data)
        cut = _doc_boundary(ends, n - val_tokens, n) if val_tokens else n
        val_path = os.path.join(data_dir, f"val_{name}.bin")
        np.asarray(data[cut:]).tofile(val_path)
        _write_ends(val_path, ends[ends > cut] - cut)
        if masks:
            mask_of(name, cut, n).tofile(mask_path(val_path))
        else:
            _drop_stale_mask(val_path)
        limit = cut if not take or name not in take else min(cut, _doc_boundary(ends, take[name], n))
        pos = 0
        while pos < limit:
            end = min(_doc_boundary(ends, pos + block, n), limit)
            blocks.append((name, pos, end))
            pos = end
        stats[name] = {"train_tokens": int(limit), "val_tokens": int(n - cut), "val_bin": os.path.abspath(val_path)}
        if masks:
            stats[name]["val_loss_mask"] = os.path.abspath(mask_path(val_path))
    order = rng.permutation(len(blocks))
    out_path = os.path.join(data_dir, "train.bin")
    total, out_ends = 0, []
    with open(out_path, "wb") as f, (open(mask_path(out_path), "wb") if masks else contextlib.nullcontext()) as fm:
        for i in order:
            name, a, b = blocks[i]
            np.asarray(srcs[name][a:b]).tofile(f)
            if masks:
                mask_of(name, a, b).tofile(fm)
            e = src_ends[name]
            out_ends.append(e[(e > a) & (e <= b)] - a + total)
            total += b - a
    _write_ends(out_path, np.concatenate(out_ends) if out_ends else np.zeros(0, dtype=np.int64))
    if not masks:
        _drop_stale_mask(out_path)
    manifest["mix"] = {"seed": seed, "block_tokens": block, "val_tokens_per_source": val_tokens, "take": take or {},
                       "train_bin": os.path.abspath(out_path), "train_tokens": int(total), "per_source": stats}
    if masks:
        manifest["mix"].update(loss_mask=os.path.abspath(mask_path(out_path)), masked_sources=sorted(masks))
    _write_manifest(data_dir, manifest)
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m simpleloop.train.data")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="tokenize text sources into <name>.bin")
    p.add_argument("--tokenizer", required=True, help="checkpoint directory with tokenizer.json")
    p.add_argument("--out", required=True)
    p.add_argument("--source", action="append", required=True, help="name:glob:field (parquet, jsonl, jsonl.gz)")
    p.add_argument("--max-docs", type=int, default=None)
    c = sub.add_parser("chat", help="render conversations (SFT data) into <name>.bin with a loss mask on the "
                       "assistant responses (<name>.mask.bin)")
    c.add_argument("--tokenizer", required=True, help="checkpoint directory (its tokenizer and chat template)")
    c.add_argument("--out", required=True)
    c.add_argument("--source", action="append", required=True,
                   help="name:glob[:field] (parquet, jsonl, jsonl.gz; records with messages / conversations / "
                        "prompt+completion, or the field holding the messages)")
    c.add_argument("--train-on", choices=TRAIN_ON, default="all", help="assistant messages trained (default: all)")
    c.add_argument("--max-tokens", type=int, default=None,
                   help="drop documents longer than this (with their end-of-document token)")
    c.add_argument("--chat-template", default=None, help="jinja file (default: the checkpoint's chat template)")
    c.add_argument("--template-kwargs", type=json.loads, default=None,
                   help='JSON object passed to the template, e.g. \'{"enable_thinking": false}\'')
    c.add_argument("--max-docs", type=int, default=None, help="conversations read per source")
    m = sub.add_parser("mix", help="held-out tails + a seeded interleave into train.bin")
    m.add_argument("--data", required=True)
    m.add_argument("--val-tokens", type=int, default=2_000_000)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--block", type=int, default=1 << 16)
    m.add_argument("--take", action="append", default=[], help="name:tokens (use only this many training tokens)")
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        man = prepare(a.tokenizer, a.out, a.source, a.max_docs)
    elif a.cmd == "chat":
        man = prepare_chat(a.tokenizer, a.out, a.source, train_on=a.train_on, max_tokens=a.max_tokens,
                           chat_template=a.chat_template, template_kwargs=a.template_kwargs, max_docs=a.max_docs)
    else:
        take = {k: int(float(v)) for k, v in (t.split(":") for t in a.take)}
        man = mix(a.data, a.val_tokens, a.seed, a.block, take)
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
