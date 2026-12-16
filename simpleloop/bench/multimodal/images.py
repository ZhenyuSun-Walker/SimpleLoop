"""Offline throughput with images (Inkling 2 Mini): fixed batches of chat prompts that each carry one
image, greedy, ignore_eos, fixed output length; the protocol of the text throughput suite.

For each batch size B: one untimed warm-up, two prefill-only runs (max_new_tokens=1; the faster one
counts: decoding, preprocessing, the vision encoder and the prompts' prefill) and one full run
(max_new_tokens=OUT). Every run gets images it has not seen before (no cache of decoded images,
encoder rows or KV can serve them: prefix caching is off in both engines and vLLM's processor
cache is off). The runs of one batch size take the same image files, varied in their pixels, so
their prompts have the same tokens (images stored at different sizes would otherwise give the two
runs of the subtraction different work). Images are handed over decoded (uint8 arrays for
SimpleLoop, PIL images for vLLM), so neither engine pays for the files' decoding. Reports
  prefill  prompts/s and tok/s  = B / t_prefill, B * (prompt tokens incl. image) / t_prefill
  decode   tok/s, ITL ms        = B * (OUT - 1) / (t_full - t_prefill)
  output   tok/s                = B * OUT / t_full
Decode and ITL are null (not measured) when OUT < 2, when the full run was not slower than the
prefill-only one, or when the two runs' prompt tokens differ (``prompt_tokens``, ``prompt_tokens_full``).

Usage:
  python -m simpleloop.bench multimodal speed images MODEL_DIR --images DIR [--engine simpleloop|vllm]
      [--batch-sizes 1,8,32] [--size 640x480] [--output-len 128]
  (python scripts/bench_images.py takes the same arguments)
vLLM is a reference point only (same token prompts and pixels); it is imported only when selected.
"""

from __future__ import annotations

import argparse
import os
import time

from .. import schema
from ..common import OURS, int_list
from ..engines import ours, vllm
from ..stats import decode_rate
from ..workloads import MARKER, PLACEHOLDER, QUESTIONS, chat_ids, load_images  # noqa: F401

SimpleLoopRunner, VllmRunner = ours.Images, vllm.Images
RUNNERS = {OURS: SimpleLoopRunner, "vllm": VllmRunner}
SUITE = dict(track="multimodal", kind="speed", suite="images")

__all__ = ["RUNNERS", "SimpleLoopRunner", "VllmRunner", "MARKER", "PLACEHOLDER", "QUESTIONS", "load_images",
           "chat_ids", "parser", "main", "SUITE"]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--images", required=True)
    p.add_argument("--engine", default=OURS, choices=sorted(RUNNERS))
    p.add_argument("--batch-sizes", default="1,8,32", type=int_list)
    p.add_argument("--size", default=None, help="resize every image to WxH (default: as stored)")
    p.add_argument("--output-len", type=int, default=128)
    p.add_argument("--max-total-tokens", type=int, default=None)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="simpleloop only: any other ServerArgs field (repeatable)")
    p.add_argument("--json-out", default=None, help="append one result record per batch size (JSON lines)")
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    t0 = time.perf_counter()
    runner = RUNNERS[a.engine](a)
    print(f"== {a.engine} images={a.images} size={a.size or 'as stored'} out={a.output_len} "
          f"init={time.perf_counter() - t0:.0f}s {runner.info}", flush=True)
    run = [0]

    def batch(b, start):
        """B prompts with images from the ``start``-th file on, in new pixels (each run its own variant)."""
        run[0] += 1
        ims = load_images(a.images, a.size, b, seed=start, variant=run[0])
        return [chat_ids(tok, QUESTIONS[i % len(QUESTIONS)]) for i in range(b)], ims

    runner.run(*batch(2, 0), 8)  # warm-up
    rows = []
    for start, b in enumerate(a.batch_sizes, start=1):  # (every run of B: the same files, so the same tokens)
        runner.run(*batch(b, start), 8)
        pre = [runner.run(*batch(b, start), 1) for _ in range(2)]
        t_pre, lens = min(pre, key=lambda x: x[0])
        t_full, lens_full = runner.run(*batch(b, start), a.output_len)
        n_tok = sum(lens)
        decode = decode_rate(b, a.output_len, t_pre, t_full) if sum(lens_full) == n_tok else None
        row = dict(engine=a.engine, batch=b, size=a.size, output_len=a.output_len, prompt_tokens=n_tok / b,
                   prompt_tokens_full=sum(lens_full) / b,
                   t_prefill=t_pre, t_full=t_full, prefill_prompts_s=b / t_pre, prefill_tok_s=n_tok / t_pre,
                   decode_tok_s=decode, output_tok_s=b * a.output_len / t_full,
                   itl_ms=1000 * (t_full - t_pre) / (a.output_len - 1) if decode is not None else None)
        rows.append(row)
        dec = f"{decode:8.1f} tok/s ITL {row['itl_ms']:6.2f} ms" if decode is not None else "n/a"
        print(f"  B={b:<4d} prompt {n_tok / b:6.0f} tok | prefill {row['prefill_prompts_s']:7.2f} prompts/s "
              f"{row['prefill_tok_s']:8.0f} tok/s ({t_pre * 1e3:7.1f} ms) | decode {dec} "
              f"| output {row['output_tok_s']:8.1f} tok/s", flush=True)
        if sum(lens_full) != n_tok:
            print(f"  B={b}: the full run's prompts had {sum(lens_full)} tokens, the prefill-only run's {n_tok}: "
                  "no decode rate", flush=True)
    model = os.path.basename(a.model.rstrip("/"))
    schema.append(a.json_out, [schema.stamp(dict(r, images=os.path.basename(a.images.rstrip("/"))), **SUITE, model=model,
                                            settings=a) for r in rows])


if __name__ == "__main__":
    main()
