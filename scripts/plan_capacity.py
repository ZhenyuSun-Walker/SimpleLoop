"""How many GPUs does a looped model need? From its config alone (no weights are read).

    python scripts/plan_capacity.py MODEL_DIR_OR_CONFIG_JSON --requests 64 --length 4096 --gpu-gb 180

Prints the model's footprint (weights, which loops share; K/V bytes per token of its KV
layout) and, for 1, 2, ... devices, the layers each would hold under the engine's balanced
layer split (``device_map="auto"``) and the tokens its KV pool would have. The first row
whose pool holds every request's KV rows is the answer: ``length`` tokens per request in whole
pages of ``--page-size`` (no prefix sharing assumed), against a pool of whole pages. A model
the engine does not split over devices gets the one-device row only. Then the same per card
for tensor parallelism (``tp_size``; embeddings, norms and the LM head are on every card).
``--gpu-gb`` is the memory free on one device before the model loads (B200: about 178 of
180 GB; H200: about 140). Windowed KV families are sized for ``--requests`` running requests
and the prefill chunk the engine resolves for the layout (printed). Weights a model sets at
load (Inkling 2's experts, in the format each stack has in the checkpoint) are counted from the
checkpoint's tensor headers: give the model directory for those.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", help="a model directory or a config.json")
    p.add_argument("--requests", type=int, default=64, help="concurrent requests")
    p.add_argument("--length", type=int, default=4096, help="tokens per request, prompt and output")
    p.add_argument("--gpu-gb", type=float, default=178.0, help="free memory per device in GiB")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--num-loops", type=int, default=None)
    p.add_argument("--kv-policy", default=None)
    p.add_argument("--mem-fraction", type=float, default=0.85, help="share of what the weights leave that KV may take")
    p.add_argument("--page-size", type=int, default=64, help="KV page size (trtllm: 64; FlashInfer: 1)")
    p.add_argument("--chunked-prefill-size", type=int, default=None,
                   help="prefill chunk in tokens (default: what the engine resolves for the model's KV layout)")
    p.add_argument("--tp-sizes", default="2,4", type=lambda s: tuple(int(x) for x in s.split(",") if x),
                   help="tensor-parallel sizes to show ('' for none)")
    p.add_argument("--max-devices", type=int, default=16)
    p.add_argument("--json", action="store_true")
    a = p.parse_args()

    import torch

    from simpleloop.distributed.layer_split import plan_capacity
    from simpleloop.utils.hf_config import HFConfig, load_hf_config

    if a.model.endswith(".json"):
        with open(a.model) as f:
            config = HFConfig(json.load(f))
    else:
        config = load_hf_config(a.model)
    try:
        plan = plan_capacity(config, requests=a.requests, length=a.length, device_bytes=a.gpu_gb * 2**30,
                             dtype=getattr(torch, a.dtype), num_loops=a.num_loops, kv_policy=a.kv_policy,
                             mem_fraction=a.mem_fraction, page_size=a.page_size, max_devices=a.max_devices,
                             chunked_prefill_size=a.chunked_prefill_size, tp_sizes=a.tp_sizes,
                             model_dir=a.model if os.path.isdir(a.model) else None)
    except ValueError as e:  # (weights it cannot count from what it was given: no plan rather than a wrong one)
        sys.exit(f"plan_capacity: {e}")
    if a.json:
        print(json.dumps(plan))
        return
    gib = 2**30
    print(f"{plan['model']}: {plan['layers']} layers x {plan['loops']} loops, KV policy {plan['kv_policy']}")
    where = (f"{plan['home_bytes'] / gib:.2f} GiB outside the layers" if plan["layer_split"]
             else "on one device: the engine does not split this model's layers")
    print(f"  weights          {plan['weight_bytes'] / gib:8.2f} GiB (loops share them; {where})")
    if plan["extra_weight_bytes"]:
        print(f"    of which       {plan['extra_weight_bytes'] / gib:8.2f} GiB set at load (experts, as the checkpoint "
              "stores them; the copies some GPUs' kernels add are not counted)")
    print(f"  K/V per token    {plan['kv_bytes_per_token'] / 2**20:8.3f} MiB (full-attention slots; {plan['kv_slots']} KV slots in all)")
    for w in plan["windowed"]:
        print(f"  window {w['window']:<5d}    {w['rows']} rows x {w['bytes_per_row'] / 2**20:.3f} MiB = {w['rows'] * w['bytes_per_row'] / gib:.2f} GiB")
    if plan["windowed"]:
        print(f"  (windowed rows for max_running_requests = {a.requests} and a prefill chunk of "
              f"{plan['chunked_prefill_size']} tokens: two chunks' rows per windowed family)")
    paged = (f", {plan['rows_needed']} KV rows in whole pages of {plan['page_size']}"
             if plan["rows_needed"] != plan["tokens_needed"] else "")
    print(f"  wanted           {a.requests} requests x {a.length} tokens = {plan['tokens_needed']} tokens{paged} "
          f"({plan['rows_needed'] * plan['kv_bytes_per_token'] / gib:.1f} GiB of K/V)")
    for row in plan["tried"]:
        if not row["fits"]:
            fit = "the weights do not fit"
        else:
            fit = (f"layers {row['layers']}, " if row["layers"] is not None else "") + f"KV pool {row['tokens']} tokens"
        mark = "  <-- enough" if row["devices"] == plan["devices"] else ""
        print(f"  {row['devices']:2d} x {a.gpu_gb:.0f} GiB: {fit}{mark}")
    if plan["devices"] is None:
        print(f"  not enough with {a.max_devices} devices" if plan["layer_split"] else
              f"  not enough on one device ({plan['model']} has no layer split; tensor parallelism below, if any)")
    if plan["tensor_parallel"]:
        print("  tensor parallelism (tp_size), per card:")
    for row in plan["tensor_parallel"]:
        if "error" in row:
            print(f"  tp {row['tp_size']}: {row['error']}")
            continue
        mark = "  <-- enough" if row["enough"] else ""
        print(f"  tp {row['tp_size']}: weights {row['weight_bytes'] / gib:.2f} GiB, K/V {row['kv_bytes_per_token'] / 2**20:.3f} MiB "
              f"per token, KV pool {row['tokens']} tokens{mark}")


if __name__ == "__main__":
    main()
