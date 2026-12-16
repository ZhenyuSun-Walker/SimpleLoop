"""Tuning profiles: what a calibration chose for one machine and model, and how a start-up
applies it.

A profile is a JSON file::

    {"key": "...", "machine": {probe}, "model": {"arch", "config_sha"}, "objective": "balanced",
     "settings": {"args": {server argument: value}, "env": {variable: value}, "overrides": {"module:ATTR": value}},
     "choices": [{"tunable", "chosen", "default", "gain", "evidence": {...}}, ...],
     "calibration_seconds": 412.0}

Start-up: ``SIMPLELOOP_TUNING_PROFILE=profile.json``. The environment part is exported when the
package is imported (``tuning.bootstrap``); the server arguments are filled in by ``Engine`` for
the arguments the caller left unset; an explicit argument or variable always wins. A profile
made for another machine or model is refused (its key does not match), not applied in part.
"""

from __future__ import annotations

import importlib
import json
import logging

from simpleloop.tuning import bootstrap

logger = logging.getLogger(__name__)


def save(path: str, profile: dict) -> None:
    with open(path, "w") as f:
        json.dump(profile, f, indent=1, sort_keys=True)
        f.write("\n")


def load(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def fill_kwargs(kwargs: dict) -> tuple[dict, dict]:
    """``Engine(**kwargs)`` with the active profile's server arguments for the ones not given.
    Returns (kwargs, report): report lists what was applied and what the caller's own values kept."""
    profile = bootstrap.load()
    if profile is None:
        return kwargs, {"profile": None, "args_applied": {}, "args_kept": {}, "env_applied": {}, "env_kept": {}}
    report = {"profile": bootstrap.state()["path"], "args_applied": {}, "args_kept": {},
              "env_applied": dict(bootstrap.state()["env_applied"]), "env_kept": dict(bootstrap.state()["env_kept"])}
    out = dict(kwargs)
    for name, value in ((profile.get("settings") or {}).get("args") or {}).items():
        if name in kwargs:
            if kwargs[name] != value:
                report["args_kept"][name] = kwargs[name]
        else:
            out[name] = value
            report["args_applied"][name] = value
    return out, report


def apply_overrides(overrides: dict) -> dict:
    """Set module attributes ``{"package.module:ATTR": value}`` (constants without a switch).
    Measurement only: such a setting needs a hook in its module before serving may rely on it."""
    done = {}
    for target, value in (overrides or {}).items():
        module, attr = target.split(":")
        mod = importlib.import_module(module)
        if not hasattr(mod, attr):
            raise AttributeError(f"{module} has no attribute {attr!r}")
        setattr(mod, attr, value)
        done[target] = value
    return done


def check(runner, report: dict) -> None:
    """After the runner exists: the profile must be for this machine and model, and the engine
    says what it took from it."""
    profile = bootstrap.load()
    if profile is None:
        return
    from simpleloop.tuning.probe import machine_key, model_signature, probe

    index = runner.device.index or 0 if runner.device.type == "cuda" else 0
    key = machine_key(probe(index), model_signature(runner.args.model_path))
    if profile.get("key") != key:
        raise RuntimeError(
            f"tuning profile {report['profile']} was calibrated for another machine, driver, engine version or "
            f"model (key {profile.get('key')}, here {key}): run scripts/autotune.py again, or unset "
            f"{bootstrap.PROFILE_ENV}")
    logger.info("tuning profile %s (%s, objective %s): arguments %s, environment %s; kept from the caller: %s",
                report["profile"], (profile.get("machine", {}).get("gpu") or {}).get("name"), profile.get("objective"),
                report["args_applied"] or "none", report["env_applied"] or "none",
                {**report["args_kept"], **report["env_kept"]} or "nothing")
