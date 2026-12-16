"""Small helpers every suite shares (standard library only)."""

from __future__ import annotations

import socket

# the engine name of this project in ``--engine`` and in result records
OURS = "simpleloop"


def conv(v: str):
    """A ``--set`` value: bool, int, float, None or the string itself."""
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    if v.lower() == "none":
        return None
    for f in (int, float):
        try:
            return f(v)
        except ValueError:
            pass
    return v


def apply_sets(kw: dict, sets: list[str]) -> dict:
    """``--set KEY=VALUE`` items into engine keyword arguments (in place)."""
    for kv in sets:
        k, v = kv.split("=", 1)
        kw[k] = conv(v)
    return kw


def int_list(s: str) -> list[int]:
    return [int(x) for x in s.split(",")]


def free_port() -> int:
    """A port nobody listens on (SGLang's default 30000 may be taken on a shared node)."""
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        return sk.getsockname()[1]
