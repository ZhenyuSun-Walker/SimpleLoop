"""Tokenized, packed training data.

Format: a flat ``uint32`` token file (``*.bin``, read with ``numpy.memmap``): documents one after the
other, each followed by the end-of-document token (``eos_id``), and next to it ``*.docs.npy``: the end
offset (exclusive) of every document. Documents are cut at these recorded ends only: the eos token may
also occur inside a document (a chat checkpoint's ``<|im_end|>`` ends every turn), and splitting there
would cut turns apart. A ``manifest.json`` records the sources, the token counts, the tokenizer and how
often the eos token occurs inside documents. (A ``*.bin`` without its ``*.docs.npy``, from an older
``prepare``, is cut at every eos token, with a warning.)

``prepare`` tokenizes text sources (parquet / jsonl / jsonl.gz) into one ``<name>.bin`` per source,
``mix`` cuts a held-out tail off each source (``val_<name>.bin``) and interleaves the rest in blocks
of whole documents, in a seeded order, into ``train.bin``:

    python -m simpleloop.train.data prepare --tokenizer MODEL_DIR --out DATA_DIR \\
        --source fineweb:'raw/fineweb/*.parquet':text --source code:'raw/code/*.json.gz':content
    python -m simpleloop.train.data mix --data DATA_DIR --val-tokens 2000000 --seed 0

``PackedTokens`` serves micro-batch ``i`` as the tokens ``[i*T, i*T + T]`` of the stream (wrapping
around at the end): the sequences are the documents (and pieces of at most ``max_seq_len`` tokens of
longer ones), each with positions from 0, attending only within itself (packed varlen). The label of a
token is the next token, except at a document's last token (-100).
"""

from __future__ import annotations

import argparse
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


class PackedTokens:
    """Micro-batches of ``tokens`` tokens from a packed token file (see the module docstring)."""

    def __init__(self, path: str, eos_id: int, tokens: int, max_seq_len: int):
        if int(tokens) < 1 or int(max_seq_len) < 1:
            raise ValueError(f"{path}: tokens per micro-batch ({tokens}) and max_seq_len ({max_seq_len}) must be >= 1")
        self.path = path
        self.data = np.memmap(path, dtype=np.uint32, mode="r")
        if len(self.data) < tokens + 2:
            raise ValueError(f"{path}: {len(self.data)} tokens, fewer than one micro-batch of {tokens}")
        self.eos_id, self.tokens, self.max_seq_len = int(eos_id), int(tokens), int(max_seq_len)
        dp = docs_path(path)
        self.ends = np.load(dp, mmap_mode="r") if os.path.exists(dp) else None
        if self.ends is None:
            logging.getLogger(__name__).warning("%s has no %s: documents are cut at every eos token (%d), also "
                                                "inside documents", path, os.path.basename(dp), self.eos_id)

    def __len__(self) -> int:
        """Micro-batches in one pass over the file."""
        return (len(self.data) - 1) // self.tokens

    def micro_batch(self, index: int) -> PackedMicroBatch:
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
        positions = np.concatenate([np.arange(n, dtype=np.int64) for n in lens])
        return PackedMicroBatch(ids, labels, positions, lens)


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


def _tokenizer(model_dir: str):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    cfg = {}
    p = os.path.join(model_dir, "tokenizer_config.json")
    if os.path.exists(p):
        with open(p) as f:
            cfg = json.load(f)
    eos = cfg.get("eos_token")
    eos = eos.get("content") if isinstance(eos, dict) else eos
    eos_id = tok.token_to_id(eos) if eos else None
    if eos_id is None:  # base checkpoints name the document separator in config.json
        with open(os.path.join(model_dir, "config.json")) as f:
            eos_id = json.load(f).get("eos_token_id")
        eos_id = eos_id[0] if isinstance(eos_id, list) else eos_id
    return tok, int(eos_id)


def _check_source_name(name: str) -> None:
    """A source name becomes ``<out>/<name>.bin``: refuse one that ``mix`` writes over (``train``,
    ``val_*``) or that leaves the directory."""
    if not name or name in (".", "..") or "/" in name or os.sep in name:
        raise ValueError(f"source name {name!r}: a plain file name is needed")
    if name == "train" or name.startswith("val_"):
        raise ValueError(f"source name {name!r}: mix writes train.bin and val_<source>.bin into the same "
                         "directory; choose another name")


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
    manifest = read_manifest(out) or {"sources": {}}
    # sources already in the directory and not prepared again here are mixed with these: their ids must mean the same
    for name, src in manifest["sources"].items():
        if name in {n for n, _, _ in specs}:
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
    for name, pattern, field in specs:
        files = sorted(glob.glob(pattern))
        if not files:
            raise FileNotFoundError(f"source {name}: nothing matches {pattern}")
        if any(fp.endswith(".parquet") for fp in files):
            try:
                import pyarrow.parquet  # noqa: F401
            except ImportError:
                raise ImportError(f"source {name}: reading .parquet files needs pyarrow (pip install pyarrow, or the "
                                  "[train] extra)") from None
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
        if n_inner:
            logging.getLogger(__name__).warning("%s: the eos token %d occurs %d times inside documents (chat turns?); "
                                                "documents are cut only at their recorded ends", name, eos_id, n_inner)
        manifest["sources"][name] = {"files": [os.path.abspath(p) for p in files], "field": field, "docs": n_doc,
                                     "tokens": n_tok, "bin": os.path.abspath(path), "docs_npy": docs_path(path),
                                     "eos_inside_documents": n_inner, "eos_id": eos_id,
                                     "tokenizer_fingerprint": fingerprint}
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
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


def mix(data_dir: str, val_tokens: int, seed: int = 0, block: int = 1 << 16,
        take: dict[str, int] | None = None) -> dict:
    """Hold out the last ``val_tokens`` of each source (``val_<name>.bin``, cut at a document
    start), and interleave the rest (or ``take[name]`` tokens of it) in blocks of about ``block``
    tokens of whole documents, in a seeded random order, into ``train.bin``; each with its document
    ends (``*.docs.npy``)."""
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
    outputs |= {docs_path(p) for p in list(outputs)}
    for name, src in manifest["sources"].items():
        b = os.path.realpath(src["bin"])
        ins = {b, docs_path(b)} | ({os.path.realpath(src["docs_npy"])} if src.get("docs_npy") else set())
        if ins & outputs:
            raise ValueError(f"source {name!r} ({src['bin']}) is a file mix writes ({sorted(ins & outputs)[0]}): "
                             "prepare it again under another name")
    rng = np.random.default_rng(seed)
    blocks = []  # (source, start, end)
    stats, srcs, src_ends = {}, {}, {}
    for name, src in sorted(manifest["sources"].items()):  # (read and checked before anything is written)
        data = srcs[name] = np.memmap(src["bin"], dtype=np.uint32, mode="r")
        ends = src_ends[name] = _doc_ends(src, data, eos_id)
        # increasing ends inside the data: every block below then ends past its start
        if len(ends) and (ends[0] < 1 or ends[-1] > len(data) or np.any(np.diff(ends) <= 0)):
            raise ValueError(f"source {name!r}: its document ends are not increasing offsets in 1..{len(data)}")
    for name in sorted(srcs):
        data, ends = srcs[name], src_ends[name]
        n = len(data)
        cut = _doc_boundary(ends, n - val_tokens, n) if val_tokens else n
        val_path = os.path.join(data_dir, f"val_{name}.bin")
        np.asarray(data[cut:]).tofile(val_path)
        _write_ends(val_path, ends[ends > cut] - cut)
        limit = cut if not take or name not in take else min(cut, _doc_boundary(ends, take[name], n))
        pos = 0
        while pos < limit:
            end = min(_doc_boundary(ends, pos + block, n), limit)
            blocks.append((name, pos, end))
            pos = end
        stats[name] = {"train_tokens": int(limit), "val_tokens": int(n - cut), "val_bin": os.path.abspath(val_path)}
    order = rng.permutation(len(blocks))
    out_path = os.path.join(data_dir, "train.bin")
    total, out_ends = 0, []
    with open(out_path, "wb") as f:
        for i in order:
            name, a, b = blocks[i]
            np.asarray(srcs[name][a:b]).tofile(f)
            e = src_ends[name]
            out_ends.append(e[(e > a) & (e <= b)] - a + total)
            total += b - a
    _write_ends(out_path, np.concatenate(out_ends) if out_ends else np.zeros(0, dtype=np.int64))
    manifest["mix"] = {"seed": seed, "block_tokens": block, "val_tokens_per_source": val_tokens, "take": take or {},
                       "train_bin": os.path.abspath(out_path), "train_tokens": int(total), "per_source": stats}
    with open(os.path.join(data_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m simpleloop.train.data")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="tokenize text sources into <name>.bin")
    p.add_argument("--tokenizer", required=True, help="checkpoint directory with tokenizer.json")
    p.add_argument("--out", required=True)
    p.add_argument("--source", action="append", required=True, help="name:glob:field (parquet, jsonl, jsonl.gz)")
    p.add_argument("--max-docs", type=int, default=None)
    m = sub.add_parser("mix", help="held-out tails + a seeded interleave into train.bin")
    m.add_argument("--data", required=True)
    m.add_argument("--val-tokens", type=int, default=2_000_000)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--block", type=int, default=1 << 16)
    m.add_argument("--take", action="append", default=[], help="name:tokens (use only this many training tokens)")
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        man = prepare(a.tokenizer, a.out, a.source, a.max_docs)
    else:
        take = {k: int(float(v)) for k, v in (t.split(":") for t in a.take)}
        man = mix(a.data, a.val_tokens, a.seed, a.block, take)
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
