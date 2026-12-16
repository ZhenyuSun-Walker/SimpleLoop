"""One measurement of one configuration, in a process of its own.

    python -m simpleloop.tuning.measure --bench throughput --args '{"page_size": 32}' \\
        --set simpleloop.layers.basic:SANDWICH_MAX_ROWS=64 --out rows.jsonl -- MODEL_DIR --batch-sizes 1,16,64

Environment switches come with the process environment (the parent sets them: the kernel modules
read them at import). ``--args`` are server arguments merged into every ``Engine(...)`` the
benchmark builds; ``--set`` are module attributes set before that. The benchmark itself is the
framework's own (``simpleloop.bench.text.throughput`` or ``.serving``, what ``scripts/bench_*.py`` run), so a
candidate is timed through the engine's graphs at the shapes the model runs, exactly as the
published tables are; its ``--json-out`` rows are the result.
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys

BENCH = {"throughput": "simpleloop.bench.text.throughput", "serving": "simpleloop.bench.text.serving"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bench", required=True, choices=sorted(BENCH))
    p.add_argument("--args", default="{}", help="JSON: server arguments merged into the engine's")
    p.add_argument("--set", action="append", default=[], metavar="MODULE:ATTR=VALUE", help="JSON value")
    p.add_argument("--out", required=True, help="the benchmark's JSON rows are appended here")
    p.add_argument("rest", nargs=argparse.REMAINDER, help="-- then the benchmark's own arguments")
    a = p.parse_args()
    rest = a.rest[1:] if a.rest and a.rest[0] == "--" else a.rest
    extra = json.loads(a.args)

    import simpleloop
    from simpleloop.tuning.profile import apply_overrides

    overrides = {}
    for item in a.set:
        target, value = item.split("=", 1)
        overrides[target] = json.loads(value)
    apply_overrides(overrides)
    engine_cls = simpleloop.Engine

    def engine(*args, **kwargs):  # the benchmark's arguments, then the candidate's on top
        return engine_cls(*args, **{**kwargs, **extra})

    simpleloop.Engine = engine
    print(f"== measure  bench={a.bench}  args={extra}  set={overrides}  env="
          f"{ {k: v for k, v in os.environ.items() if k.startswith('SIMPLELOOP_') and k != 'SIMPLELOOP_TEST_DEVICE'} }",
          flush=True)
    module = BENCH[a.bench]  # (scripts/bench_*.py are thin wrappers of these modules)
    sys.argv = [module, *rest, "--json-out", a.out]
    try:
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    finally:
        # the kernel-tier choices this start made (timed at first use: they can differ between starts)
        gemm = sys.modules.get("simpleloop.kernels.gemm")
        if gemm is not None and gemm._CHOICE:
            import collections

            by = collections.Counter(gemm._CHOICE.values())
            pick = {f"{m}x{n}x{k}": v for (m, n, k, _), v in sorted(gemm._CHOICE.items())}
            print(f"== gemm choices {dict(by)}: {json.dumps(pick, sort_keys=True)}", flush=True)


if __name__ == "__main__":
    main()
