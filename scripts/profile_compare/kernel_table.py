"""Per-kernel tables from the JSON lines that prof_ours.py / prof_vllm.py write with --json-out.

  python kernel_table.py FILE [FILE ...] [--tag "B=16"] [--top 60] [--seq N]

For every profile whose tag contains --tag: each kernel's launches per step, critical-path ms and span ms, ranked by
critical-path time, with the totals. --seq N prints the first N kernels of one step in launch order instead (to count
the kernels of a layer visit).
"""

from __future__ import annotations

import argparse
import json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--tag", default="")
    p.add_argument("--top", type=int, default=60)
    p.add_argument("--seq", type=int, default=0)
    p.add_argument("--width", type=int, default=90)
    a = p.parse_args()
    for path in a.files:
        for line in open(path):
            r = json.loads(line)
            if a.tag not in r["tag"]:
                continue
            ks = r["kernels"]
            n = sum(v[0] for v in ks.values())
            excl = sum(v[1] for v in ks.values())
            print(f"\n== {r['tag']}  wall {r['wall_ms']:.2f} ms  critical path {excl / 1e3:.3f} ms  {n:.0f} kernels  ({path.split('/')[-1]})")
            if a.seq:
                for i, (name, us) in enumerate(r.get("seq", [])[: a.seq]):
                    print(f"  {i:5d} {us:8.2f} us  {name[:a.width]}")
                continue
            print(f"  {'launches':>8s} {'excl ms':>8s} {'us each':>8s} {'span ms':>8s}  kernel")
            for name, (cnt, ex, span) in sorted(ks.items(), key=lambda kv: -kv[1][1])[: a.top]:
                print(f"  {cnt:8.1f} {ex / 1e3:8.3f} {ex / max(cnt, 1e-9):8.2f} {span / 1e3:8.3f}  {name[:a.width]}")


if __name__ == "__main__":
    main()
