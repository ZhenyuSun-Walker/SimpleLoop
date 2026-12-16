"""Read a tuning profile before anything else of the package is imported (standard library only).

Several kernel switches are read when their modules are imported, so a profile's environment
part has to be in ``os.environ`` before ``import simpleloop`` goes on. ``SIMPLELOOP_TUNING_PROFILE``
names the profile (written by ``scripts/autotune.py``). A variable the user set stays as it is.
"""

from __future__ import annotations

import json
import os

from simpleloop import _env_compat

PROFILE_ENV = "SIMPLELOOP_TUNING_PROFILE"
_state: dict = {"path": None, "profile": None, "env_applied": {}, "env_kept": {}}


def load() -> dict | None:
    """The profile named by ``SIMPLELOOP_TUNING_PROFILE`` (None without one), its environment
    switches exported. Idempotent; an unreadable profile is an error, since the user asked for it."""
    path = os.environ.get(PROFILE_ENV)
    if not path:
        return None
    if _state["path"] == path:
        return _state["profile"]
    try:
        with open(path) as f:
            profile = json.load(f)
    except (OSError, ValueError) as e:
        raise RuntimeError(f"{PROFILE_ENV}={path!r}: cannot read the tuning profile ({e})") from e
    applied, kept = {}, {}
    for name, value in ((profile.get("settings") or {}).get("env") or {}).items():
        name, value = _env_compat.profile_name(name, path), str(value)  # a former name: the new one
        if name in os.environ and os.environ[name] != value:
            kept[name] = os.environ[name]  # the user's own setting wins
        else:
            os.environ[name] = value
            applied[name] = value
    _state.update(path=path, profile=profile, env_applied=applied, env_kept=kept)
    return profile


def state() -> dict:
    return _state
