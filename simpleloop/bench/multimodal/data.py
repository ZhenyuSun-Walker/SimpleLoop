"""The multimodal accuracy datasets: public Hugging Face datasets, downloaded once without a token and converted
to a form every engine's environment reads with the standard library (vLLM's has no pyarrow):

    DIR/<prepared>/items.jsonl     one JSON object per item (question, options, answer, image paths, ...)
    DIR/<prepared>/images/...      the images' bytes as stored in the dataset (never re-encoded), each file named
                                   after its item and a digest of its bytes

    python -m simpleloop.bench data prepare mmmu --src $DATA/MMMU --out $DATA/bench          # parquet already here
    python -m simpleloop.bench data prepare chartqa --download --src $DATA/ChartQA --out $DATA/bench

``--download`` fetches the parquet files into ``--src`` first (``huggingface_hub``, ``token=False``: the datasets
are public; no token is read or stored). Compute nodes are offline: prepare on a login node. Reading parquet
needs pyarrow.
"""

from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import json
import os

# the files to fetch per task: (repo, allow patterns)
SOURCES = {
    "mmmu": ("MMMU/MMMU", ["*/validation-*.parquet", "*/dev-*.parquet", "README.md"]),
    "chartqa": ("HuggingFaceM4/ChartQA", ["data/test-*.parquet", "README.md"]),
}


def image_ext(data: bytes) -> str:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data[:2] == b"BM":
        return ".bmp"
    return ".img"


def _write_image(out_dir: str, stem: str, data: bytes) -> str:
    """The image's path below ``out_dir``: ``images/<stem>-<digest of the bytes><ext>``. A file of that name holds
    these bytes, so one left by an earlier preparation is reused only when it is the same image (a name from the
    item alone could pair a re-prepared item with an older version's image); a new one is written whole first."""
    rel = os.path.join("images", f"{stem}-{hashlib.sha256(data).hexdigest()[:16]}{image_ext(data)}")
    path = os.path.join(out_dir, rel)
    if not os.path.exists(path):
        with open(path + ".tmp", "wb") as f:
            f.write(data)
        os.replace(path + ".tmp", path)
    return rel


def _rows(paths: list[str]):
    import pyarrow.parquet as pq

    for p in paths:
        yield from pq.read_table(p).to_pylist()


def prepare_mmmu(src: str, out_dir: str, split: str = "validation") -> int:
    """MMMU (30 subjects): ``id``, ``subject``, ``question``, ``options`` (a list), ``answer`` (a letter, a string,
    or a list of accepted strings for some open questions), ``question_type`` and the images ``image_1`` ...
    ``image_7`` in order."""
    files = sorted(glob.glob(os.path.join(src, "*", f"{split}-*.parquet")))
    if not files:
        raise SystemExit(f"no MMMU {split} parquet files under {src} (--download fetches them)")
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    n = 0
    with open(os.path.join(out_dir, "items.jsonl.tmp"), "w") as f:
        for path in files:
            subject = os.path.basename(os.path.dirname(path))
            for r in _rows([path]):
                images = []
                for i in range(1, 8):
                    im = r.get(f"image_{i}")
                    if im and im.get("bytes"):
                        images.append(_write_image(out_dir, f"{r['id']}_{i}", im["bytes"]))
                answer = r["answer"]
                if isinstance(answer, str) and answer.startswith("[") and answer.endswith("]"):
                    try:
                        answer = [str(x) for x in ast.literal_eval(answer)]
                    except (ValueError, SyntaxError):
                        pass
                item = dict(id=r["id"], subject=subject, subfield=r.get("subfield"), question=r["question"],
                            options=ast.literal_eval(r["options"]) if r.get("options") else [], answer=answer,
                            question_type=r["question_type"], img_type=r.get("img_type"),
                            topic_difficulty=r.get("topic_difficulty"), images=images)
                f.write(json.dumps(item) + "\n")
                n += 1
    os.replace(os.path.join(out_dir, "items.jsonl.tmp"), os.path.join(out_dir, "items.jsonl"))
    return n


def prepare_chartqa(src: str, out_dir: str, split: str = "test") -> int:
    """ChartQA: ``id`` (chartqa_<split>_<row>), ``question``, ``answer`` (a list of accepted strings), ``source``
    (human / augmented) and the chart image."""
    files = sorted(glob.glob(os.path.join(src, "**", f"{split}-*.parquet"), recursive=True))
    if not files:
        raise SystemExit(f"no ChartQA {split} parquet files under {src} (--download fetches them)")
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    n = 0
    with open(os.path.join(out_dir, "items.jsonl.tmp"), "w") as f:
        for r in _rows(files):
            iid = f"chartqa_{split}_{n:05d}"
            label = r["label"] if isinstance(r["label"], list) else [r["label"]]
            item = dict(id=iid, question=r["query"], answer=[str(x) for x in label],
                        source="human" if int(r.get("human_or_machine", 0)) == 0 else "augmented",
                        images=[_write_image(out_dir, iid, r["image"]["bytes"])])
            f.write(json.dumps(item) + "\n")
            n += 1
    os.replace(os.path.join(out_dir, "items.jsonl.tmp"), os.path.join(out_dir, "items.jsonl"))
    return n


PREPARE = {"mmmu": prepare_mmmu, "chartqa": prepare_chartqa}


def download(task: str, src: str) -> None:
    """The task's parquet files into ``src`` (public datasets: ``token=False``)."""
    from huggingface_hub import snapshot_download

    repo, patterns = SOURCES[task]
    os.makedirs(src, exist_ok=True)
    snapshot_download(repo, repo_type="dataset", allow_patterns=patterns, local_dir=src, token=False)


def load_items(data_dir: str, prepared: str) -> list[dict]:
    """A prepared dataset's items, each with ``image_paths``: its images' absolute paths."""
    root = os.path.join(data_dir, prepared)
    path = os.path.join(root, "items.jsonl")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: python -m simpleloop.bench data prepare ... --out {data_dir}")
    items = []
    with open(path) as f:
        for line in f:
            if line.strip():
                it = json.loads(line)
                it["image_paths"] = [os.path.join(root, p) for p in it.get("images", [])]
                items.append(it)
    return items


def main(argv=None) -> None:
    from ..registry import TASKS

    p = argparse.ArgumentParser(prog="python -m simpleloop.bench data", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare", help="convert a downloaded dataset (or --download it first)")
    pp.add_argument("task", choices=sorted(PREPARE))
    pp.add_argument("--src", required=True, help="the dataset's parquet files (as downloaded from the Hub)")
    pp.add_argument("--out", required=True, help="the prepared datasets' root (the accuracy suite's --data-dir)")
    pp.add_argument("--download", action="store_true", help="fetch the parquet files into --src first (no token)")
    a = p.parse_args(argv)
    if a.download:
        download(a.task, a.src)
    out_dir = os.path.join(a.out, TASKS[a.task].extra["prepared"])
    n = PREPARE[a.task](a.src, out_dir)
    print(f"{a.task}: {n} items -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
