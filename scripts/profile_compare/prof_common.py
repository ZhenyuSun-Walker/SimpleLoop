"""Shared kernel categorisation / report for the decode-step profiles (ours, vLLM, SGLang)."""

from __future__ import annotations

import collections
import re

# order matters: the first match wins
CATS = [
    ("norm", r"norm|Norm"),
    ("rope", r"rope|Rope|rotary|Rotary"),
    ("kv_write", r"reshape_and_cache|concat_and_cache|store_kv|set_kv|index_elementwise|kv_buffer|copy_kv|KvCache.*[Ss]tore"),
    ("attention", r"BatchDecode|BatchPrefill|fmha|Fmha|xqa|Xqa|MergeSt|merge_state|flash_attn|flash_fwd|FlashAttn|"
                  r"attention|Attention|_attn|attn_|Attn"),
    ("activation", r"silu|Silu|act_and_mul|gelu|Gelu|swiglu"),
    ("gemm", r"nvjet|gemm|Gemm|GEMM|cutlass|xmma|gemv|Gemv|cublas|splitK|sm100_|sm90_"),
    ("triton(other)", r"triton|^_"),
    ("elementwise", r"elementwise|vectorized|unrolled"),
    ("copy/fill", r"copy|Copy|memcpy|Memcpy|fill|Fill|CatArray|memset"),
    ("sampling/reduce", r"argmax|Argmax|sort|Sort|topk|TopK|reduce|Reduce|sampl|softmax|Softmax"),
]


def cat_of(name: str) -> str:
    for c, pat in CATS:
        if re.search(pat, name):
            return c
    return "other"


def exclusive_times(kernels, steps: int) -> dict[str, float]:
    """Per-step critical-path microseconds by kernel name: the part of each kernel not
    overlapped by the kernels before it. Under PDL a kernel launches early and waits for
    its predecessor, so its span also counts the predecessor's time (a 2.5 us kernel can
    show 20+ us); kernels: objects with ``.name`` and ``.time_range`` (torch.profiler)."""
    excl: dict[str, float] = collections.Counter()
    covered = None
    for k in sorted(kernels, key=lambda k: k.time_range.start):
        s0, s1 = k.time_range.start, k.time_range.end
        covered = s0 if covered is None else covered
        excl[k.name] += max(0.0, s1 - max(s0, covered)) / steps
        covered = max(covered, s1)
    return excl


def sequence(kernels, steps: int) -> list[list]:
    """One step's kernels in start order, each with its critical-path microseconds: the first
    len(kernels) / steps of them (steps of a decode graph launch the same kernels in the same order)."""
    ks = sorted(kernels, key=lambda k: k.time_range.start)
    out, covered = [], None
    for k in ks[: round(len(ks) / steps)]:
        s0, s1 = k.time_range.start, k.time_range.end
        covered = s0 if covered is None else covered
        out.append([k.name, max(0.0, s1 - max(s0, covered))])
        covered = max(covered, s1)
    return out


def report(tag: str, wall_ms: float, names: dict[str, float], times_us: dict[str, float], top: int = 14,
           excl_us: dict[str, float] | None = None, dump: str | None = None, seq: list | None = None) -> None:
    """names / times_us: per-step kernel counts and microseconds by kernel name; with
    excl_us (``exclusive_times``) the top kernels are ranked by critical-path time.
    ``dump``: append every kernel as one JSON line {tag, wall_ms, kernels: {name: [count,
    exclusive us, span us]}, seq: one step's kernels in order (``sequence``)} to this file
    (``kernel_table.py`` prints such profiles side by side)."""
    if dump:
        import json

        with open(dump, "a") as f:
            f.write(json.dumps({"tag": tag, "wall_ms": wall_ms, "seq": seq or [], "kernels": {
                k: [names.get(k, 0), (excl_us or {}).get(k, 0.0), us] for k, us in times_us.items()}}) + "\n")
    busy = sum(times_us.values()) / 1e3
    n = sum(names.values())
    print(f"\n  [{tag}] wall {wall_ms:.2f} ms/step | kernel time {busy:.2f} ms/step "
          f"({100 * busy / max(wall_ms, 1e-9):.0f}% of wall) | {n:.0f} kernels/step", flush=True)
    cn, ct = collections.Counter(), collections.Counter()
    for k, us in times_us.items():
        c = cat_of(k)
        cn[c] += names.get(k, 0)
        ct[c] += us
    print(f"    {'category':18s} {'kernels':>8s} {'ms/step':>8s} {'%':>5s}")
    for c, us in ct.most_common():
        print(f"    {c:18s} {cn[c]:8.0f} {us / 1e3:8.3f} {100 * us / 1e3 / max(busy, 1e-9):5.1f}")
    if excl_us is not None:
        print(f"    critical path {sum(excl_us.values()) / 1e3:.2f} ms/step; top kernels (exclusive ms, span ms, count per step):")
        for k, us in sorted(excl_us.items(), key=lambda kv: -kv[1])[:top]:
            print(f"      {us / 1e3:7.3f} {times_us.get(k, 0) / 1e3:7.3f} {names.get(k, 0):6.1f}  {k[:100]}")
        return
    print("    top kernels (ms/step, count/step):")
    for k, us in sorted(times_us.items(), key=lambda kv: -kv[1])[:top]:
        print(f"      {us / 1e3:7.3f} {names.get(k, 0):6.1f}  {k[:110]}")
