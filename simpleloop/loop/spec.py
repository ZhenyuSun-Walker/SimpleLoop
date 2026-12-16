"""What a looped checkpoint declares about its depth and KV semantics."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

# KV policy names shared by models, the cache layout and the schedule record.
PER_LOOP = "per_loop"  # every (layer, loop) visit owns a KV slot
LAST_LOOP = "last_loop"  # all loops of a layer share one slot; each loop overwrites it
# Converted checkpoints (``train/retrofit.py``; ``build_layout``): ``share_prev(k)`` - passes 1..k own a slot, every
# later pass reads pass k's KV and writes none (``share_prev`` = k 1: passes 2+ read pass 1's); ``first_global_window(w)``
# - pass 1 owns a full slot, passes 2+ own a w-token window slot and also read pass 1's slot (IQuest / GLM-5.4).
SHARE_PREV = "share_prev"
FIRST_GLOBAL_WINDOW = "first_global_window"


def parse_kv_policy(policy: str) -> tuple[str, int | None]:
    """``"name"`` or ``"name(n)"`` -> (name, n or None). ``share_prev`` takes an optional n >= 1 (the passes that own
    a slot), ``first_global_window`` a required window n >= 1; other names take none."""
    name, arg = policy, None
    if policy.endswith(")") and "(" in policy:
        name, _, rest = policy[:-1].partition("(")
        try:
            arg = int(rest)
        except ValueError:
            raise ValueError(f"KV policy {policy!r}: the argument must be an integer") from None
    if name == FIRST_GLOBAL_WINDOW and (arg is None or arg < 1):
        raise ValueError(f"KV policy {policy!r}: first_global_window(w) needs a window w >= 1")
    if name == SHARE_PREV and arg is not None and arg < 1:
        raise ValueError(f"KV policy {policy!r}: share_prev(k) needs k >= 1")
    if arg is not None and name not in (SHARE_PREV, FIRST_GLOBAL_WINDOW):
        raise ValueError(f"KV policy {policy!r}: {name} takes no argument")
    return name, arg


@dataclass(frozen=True)
class LoopSpec:
    """Static depth contract of a checkpoint.

    ``min_loops``/``max_loops`` is the depth range the checkpoint was trained or
    validated with. Running outside it (or with an undeclared KV policy) is refused
    unless ``ServerArgs.allow_untrained_loop_config`` is set: shallower depth is not a
    free knob (e.g. halving Ouro's depth raises harmful compliance ~5x), and deeper
    than trained usually degrades quality.
    """

    default_loops: int
    min_loops: int
    max_loops: int
    kv_policies: tuple[str, ...] = (PER_LOOP,)
    has_exit_gate: bool = False

    def __post_init__(self) -> None:
        if not (1 <= self.min_loops <= self.default_loops <= self.max_loops):
            raise ValueError(f"invalid LoopSpec depth range: {self}")
        if not self.kv_policies:
            raise ValueError("LoopSpec needs at least one KV policy")

    @classmethod
    def fixed(cls, loops: int, kv_policies: tuple[str, ...] = (PER_LOOP,)) -> "LoopSpec":
        return cls(loops, loops, loops, kv_policies)

    @property
    def default_kv_policy(self) -> str:
        return self.kv_policies[0]

    def check_loops(self, num_loops: int, allow_untrained: bool = False, name: str = "num_loops") -> int:
        """``num_loops`` as an int, if it is a depth this checkpoint runs (``name``: the setting, for the message)."""
        # (a float or a bool passed the range test, and a float then failed inside the forward's loop)
        if isinstance(num_loops, bool) or not isinstance(num_loops, Integral):
            raise ValueError(f"{name} must be an integer, got {num_loops!r}")
        num_loops = int(num_loops)
        if num_loops < 1:
            raise ValueError(f"{name} must be >= 1, got {num_loops}")
        if not allow_untrained and not (self.min_loops <= num_loops <= self.max_loops):
            raise ValueError(
                f"{name}={num_loops} is outside the checkpoint's trained range "
                f"[{self.min_loops}, {self.max_loops}]"
            )
        return num_loops

    def check_kv_policy(self, policy: str, allow_untrained: bool = False) -> str:
        if not allow_untrained and policy not in self.kv_policies:
            raise ValueError(
                f"KV policy {policy!r} is not declared by this checkpoint "
                f"(declared: {self.kv_policies})"
            )
        return policy


@dataclass(frozen=True)
class LoopRuntime:
    """Runtime choices handed to a model's constructor."""

    max_loops: int  # deepest request the KV layout must accommodate
    kv_policy: str
    expert_precision: str = "checkpoint"  # see ServerArgs.expert_precision
    swiglu_math: str = "auto"  # see ServerArgs.swiglu_math
    vision: bool = True  # build a checkpoint's vision tower (ServerArgs.disable_vision)
    cuda_graph: bool = True  # a model may capture CUDA graphs of its own (ServerArgs.disable_cuda_graph)
