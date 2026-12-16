"""Where the time of LFlash rounds goes, from a torch.profiler chrome trace.

``bench_lflash.py --profile-steps N`` names the phases of a round with ``record_function``
ranges (``lf.draft#n``, ``lf.loop1#n``, ``lf.decide``, ``lf.deep#n``, ``lf.verify#n``,
``sch.finish``, ``sch.prefill``, ``sch.step``; ``#n``: requests in the pass) and exports
the trace. This summary attributes

* every kernel's GPU time to the range its launch came from (graph replays launch many
  kernels under one correlation id), and
* every stretch where the GPU ran nothing to the ranges the host was in meanwhile (the
  innermost one at each moment),

so that "GPU idle while the host decides" and "GPU busy with the drafter" read off directly.

  python scripts/profile_compare/lflash_trace.py trace.json [--per 60]
"""

from __future__ import annotations

import argparse
import bisect
import collections
import json


def _leaf_segments(ranges):
    """Non-overlapping (start, end, name) pieces of properly nested ranges, labelled by the
    innermost range open over each piece."""
    bounds = []
    for s, e, n in ranges:
        bounds.append((s, 1, n))
        bounds.append((e, 0, n))
    bounds.sort(key=lambda x: (x[0], x[1]))
    segs, stack, last = [], [], None
    for t, kind, n in bounds:
        if stack and last is not None and t > last:
            segs.append((last, t, stack[-1]))
        if kind == 1:
            stack.append(n)
        elif n in stack:
            stack.reverse()
            stack.remove(n)  # the most recent open range of that name
            stack.reverse()
        last = t
    return segs


def _label_at(segs, starts, t):
    i = bisect.bisect_right(starts, t) - 1
    if i >= 0 and segs[i][0] <= t < segs[i][1]:
        return segs[i][2]
    return "(no range)"


def summarize(path: str, per: float | None = None, by_size: bool = True) -> dict:
    with open(path) as f:
        tr = json.load(f)
    events = tr["traceEvents"] if isinstance(tr, dict) else tr
    kernels, launch_ts, ranges = [], {}, []
    for e in events:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat", "")
        args = e.get("args", {}) or {}
        if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            kernels.append((float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0)), args.get("correlation"), e["name"]))
        elif cat in ("cuda_runtime", "cuda_driver"):
            c = args.get("correlation")
            if c is not None:
                launch_ts[c] = float(e["ts"])
        elif cat == "user_annotation" and e["name"].startswith(("lf.", "sch.")):
            ranges.append((float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0)), e["name"]))
    if not kernels or not ranges:
        raise SystemExit(f"{path}: no kernels or no lf./sch. ranges")
    segs = _leaf_segments(ranges)
    starts = [s for s, _, _ in segs]
    t0 = min(min(k[0] for k in kernels), min(r[0] for r in ranges))
    t1 = max(max(k[1] for k in kernels), max(r[1] for r in ranges))
    wall = t1 - t0

    def key(name):
        return name if by_size else name.split("#")[0]

    gpu = collections.Counter()
    for s, e, c, _ in kernels:
        lt = launch_ts.get(c)
        gpu[key(_label_at(segs, starts, lt)) if lt is not None else "(no launch)"] += e - s
    # GPU busy = union of kernel intervals; the gaps, attributed to the host's ranges meanwhile
    busy, idle = 0.0, collections.Counter()
    ks = sorted((s, e) for s, e, _, _ in kernels)
    gaps, cs, ce = [], None, None
    for s, e in ks:
        if cs is None:
            cs, ce = s, e
        elif s > ce:
            busy += ce - cs
            gaps.append((ce, s))
            cs, ce = s, e
        else:
            ce = max(ce, e)
    busy += ce - cs
    if ks[0][0] > t0:
        gaps.insert(0, (t0, ks[0][0]))
    if ce < t1:
        gaps.append((ce, t1))
    for gs, ge in gaps:  # segments are sorted and disjoint: sum the overlaps
        covered = 0.0
        i = max(0, bisect.bisect_right(starts, gs) - 1)
        while i < len(segs) and segs[i][0] < ge:
            s, e, n = segs[i]
            ov = min(e, ge) - max(s, gs)
            if ov > 0:
                idle[key(n)] += ov
                covered += ov
            i += 1
        idle["(no range)"] += (ge - gs) - covered
    cpu, count = collections.Counter(), collections.Counter()
    for s, e, n in ranges:
        cpu[key(n)] += e - s
        count[key(n)] += 1
    steps = count.get("sch.step", 0) or 1
    per = per or steps
    print(f"  trace {path}: {steps} steps, wall {wall / 1e3:.1f} ms ({wall / 1e3 / per:.2f} ms per step), "
          f"GPU busy {busy / 1e3 / per:.2f} ms per step ({100 * busy / wall:.0f}%), idle {(wall - busy) / 1e3 / per:.2f}",
          flush=True)
    names = sorted(set(cpu) | set(gpu) | set(idle), key=lambda n: -(gpu.get(n, 0) + idle.get(n, 0)))
    print(f"    {'range':22s} {'calls/step':>10s} {'host ms':>8s} {'GPU ms':>8s} {'GPU ms/call':>11s} {'GPU idle ms':>11s}  (per step)")
    for n in names:
        c = count.get(n, 0)
        print(f"    {n:22s} {c / per:10.2f} {cpu.get(n, 0) / 1e3 / per:8.2f} {gpu.get(n, 0) / 1e3 / per:8.2f} "
              f"{(gpu.get(n, 0) / 1e3 / c) if c else 0:11.3f} {idle.get(n, 0) / 1e3 / per:11.2f}", flush=True)
    return {"steps": steps, "wall_ms": wall / 1e3, "busy_ms": busy / 1e3,
            "gpu_ms": {k: v / 1e3 for k, v in gpu.items()}, "idle_ms": {k: v / 1e3 for k, v in idle.items()},
            "host_ms": {k: v / 1e3 for k, v in cpu.items()}, "calls": dict(count)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("trace")
    p.add_argument("--per", type=float, default=None, help="divide by this many steps (default: the sch.step ranges)")
    p.add_argument("--merge-sizes", action="store_true", help="one row per phase, not per phase and batch size")
    a = p.parse_args()
    summarize(a.trace, a.per, not a.merge_sizes)


if __name__ == "__main__":
    main()
