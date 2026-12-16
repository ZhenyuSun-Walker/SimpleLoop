"""Calibrate SimpleLoop's settings for this machine and one model, and write a tuning profile.

    python scripts/autotune.py MODEL_DIR --out profile.json [--objective balanced|throughput|latency]
    SIMPLELOOP_TUNING_PROFILE=profile.json python ...   # every later start reads it

What it does: a static probe of the machine (GPU, driver, CPU, libraries); then, for every setting
that has candidates on this GPU and model, each candidate through the engine's own benchmark in a
process of its own, against the defaults measured twice. A candidate is taken only if it beats the
default by more than ``--margin`` and by more than twice the defaults' run-to-run spread. The
profile holds the chosen server arguments and environment switches with every measured number.
Constants that have no switch yet are measured too and reported under ``needs_hook``; a profile
does not carry them.

    --probe-only     print the probe and the applicable tunables, measure nothing
    --only a,b       tunables by name (see simpleloop/tuning/tunables.py)
    --workloads      fixed (decode steps and prefill at fixed batches), online (Poisson arrivals)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--out", default=None, help="the profile to write")
    p.add_argument("--objective", default="balanced", choices=["throughput", "latency", "balanced"])
    p.add_argument("--workloads", default="fixed", type=lambda s: s.split(","))
    p.add_argument("--only", default=None, type=lambda s: s.split(","))
    p.add_argument("--margin", type=float, default=0.02, help="least gain (log ratio) for leaving a default")
    p.add_argument("--batch-sizes", default="1,16,64")
    p.add_argument("--input-len", type=int, default=1024)
    p.add_argument("--output-len", type=int, default=128)
    p.add_argument("--online-rate", type=float, default=16.0)
    p.add_argument("--online-prompts", type=int, default=128)
    p.add_argument("--online-max-running", type=int, default=64)
    p.add_argument("--online-range-ratio", type=float, default=1.0)
    p.add_argument("--log-dir", default=None)
    p.add_argument("--no-confirm", action="store_true", help="skip the final tuned-against-default run")
    p.add_argument("--probe-only", action="store_true")
    p.add_argument("--no-measure", action="store_true", help="skip the few-second measured probe (compute, bandwidth, launch, host)")
    a = p.parse_args()

    from simpleloop.tuning import calibrate as cal
    from simpleloop.tuning.probe import family, machine_key, model_signature, probe
    from simpleloop.tuning.profile import save
    from simpleloop.tuning.tunables import applicable

    t0 = time.time()
    env = probe()
    model = model_signature(a.model)
    fam = family(model["arch"])
    key = machine_key(env, model)
    gpu = env.get("gpu") or {}
    print(f"== probe  gpu={gpu.get('name')}  capability={gpu.get('capability')}  sms={gpu.get('sms')}  "
          f"memory={gpu.get('memory_gib')} GiB  l2={gpu.get('l2_mib')} MiB  driver={gpu.get('driver')}  "
          f"sm_clock={gpu.get('sm_clock_mhz')}/{gpu.get('sm_clock_max_mhz')} MHz  tenants={gpu.get('other_tenants')}  "
          f"mps={gpu.get('mps_thread_percentage')}", flush=True)
    print(f"== probe  cpu={env['cpu']['model']}  cores={env['cpu']['cores_available']}/{env['cpu']['cores_total']}  "
          f"load={env['cpu']['loadavg']}  libs={env['libs']}", flush=True)
    print(f"== model  {os.path.basename(a.model.rstrip('/'))}  arch={model['arch']}  family={fam}  key={key}", flush=True)
    if not a.no_measure:
        from simpleloop.tuning.probe import measure

        env["measured"] = measure()
        print(f"== measured  {env['measured']}", flush=True)
    for workload in a.workloads:
        for t in applicable(env, fam, workload, a.only):
            print(f"  tunable [{workload}] {t.name} ({t.kind} {t.target}{', needs a hook' if t.needs_hook else ''}; "
                  f"{t.decided_by}): {t.candidates(env, fam)}", flush=True)
    if a.probe_only:
        return
    workloads = {}
    if "fixed" in a.workloads:
        workloads["fixed"] = ["--batch-sizes", a.batch_sizes, "--input-len", str(a.input_len), "--output-len", str(a.output_len)]
    if "online" in a.workloads:
        workloads["online"] = ["--mode", "online", "--num-prompts", str(a.online_prompts), "--request-rate", str(a.online_rate),
                               "--max-running", str(a.online_max_running), "--input-len", str(a.input_len),
                               "--output-len", str(a.output_len), "--range-ratio", str(a.online_range_ratio)]
    log_dir = a.log_dir or (os.path.splitext(a.out)[0] + "_logs" if a.out else "autotune_logs")
    runner = cal.Runner(a.model, workloads, log_dir)
    result = cal.calibrate(runner, env, fam, a.objective, a.margin, a.only, confirm=not a.no_confirm)
    seconds = round(time.time() - t0, 1)
    profile = {"key": key, "machine": env, "model": {**model, "family": fam, "path": a.model}, "objective": a.objective,
               "workloads": workloads, "settings": result["settings"], "needs_hook": result["needs_hook"],
               "choices": result["choices"], "confirm": result["confirm"], "runs": runner.runs,
               "calibration_seconds": seconds, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    print(f"== chosen  args={result['settings']['args']}  env={result['settings']['env']}  "
          f"needs_hook={result['needs_hook']}  runs={len(runner.runs)}  seconds={seconds}", flush=True)
    if a.out:
        save(a.out, profile)
        print(f"== profile written to {a.out}", flush=True)


if __name__ == "__main__":
    main()
