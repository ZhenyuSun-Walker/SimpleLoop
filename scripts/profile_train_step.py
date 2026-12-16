"""Profile one training step on one GPU: wall time, GPU busy time, and device time by kernel class.

    python scripts/profile_train_step.py -- --model CKPT --data train.bin --out /tmp/p --loss retrofit ...

(everything after ``--`` is ``python -m simpleloop.train``'s command line; ``--steps`` is set here)
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

CLASSES = [
    ("gemm", ("gemm", "nvjet", "cutlass", "sm100_xmma", "cublas", "matmul", "Kernel2")),
    ("attention", ("flash", "fmha", "FlashAttention", "attn")),
    ("nccl", ("nccl",)),
    ("softmax/ce", ("softmax", "nll", "cross_entropy", "log_softmax")),
    ("reduce", ("reduce_kernel", "Reduce")),
    ("copy/cast", ("copy", "Copy", "cast", "to_copy", "CatArrayBatched", "cat")),
    ("elementwise", ("elementwise", "vectorized", "unrolled", "Elementwise")),
]


def main() -> None:
    argv = sys.argv[1:]
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    from simpleloop.train.__main__ import build_parser, config_from_args
    from simpleloop.train.trainer import LoopTrainer

    args = build_parser().parse_args(argv + ["--steps", "8", "--no-resume"])
    tr = LoopTrainer(config_from_args(args))
    for _ in range(3):
        tr.train_step()
    torch.cuda.synchronize()
    t = time.perf_counter()
    m = tr.train_step()
    wall_plain = time.perf_counter() - t
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        tr.train_step()
        torch.cuda.synchronize()
    events = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    busy = sum(e.device_time for e in events) / 1e6  # (us -> s; overlapping kernels counted twice)
    by_class: dict[str, float] = {}
    by_name: dict[str, float] = {}
    for e in events:
        name = e.name
        cls = next((c for c, keys in CLASSES if any(k in name for k in keys)), "other")
        by_class[cls] = by_class.get(cls, 0.0) + e.device_time / 1e6
        by_name[name[:90]] = by_name.get(name[:90], 0.0) + e.device_time / 1e6
    print(f"PROFILE wall {wall_plain:.3f}s (unprofiled step)  kernel time {busy:.3f}s  kernels {len(events)}  "
          f"tok/s/gpu {m['tok_s_gpu']:.0f}  mfu {m.get('mfu', 0):.3f}  depths {m['depths']}")
    for c, v in sorted(by_class.items(), key=lambda x: -x[1]):
        print(f"  {c:12s} {v:7.3f}s  {100 * v / busy:5.1f}%")
    print("  top kernels:")
    for n, v in sorted(by_name.items(), key=lambda x: -x[1])[:25]:
        print(f"    {v * 1e3:8.1f} ms  {n}")
    tr.close()


if __name__ == "__main__":
    main()
