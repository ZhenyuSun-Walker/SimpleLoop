"""Request-level depth head: ``num_loops="auto"`` (docs/user_guide/loop_depth.md#automatic-depth).

A tiny head picks one depth per request from its prompt, after the first pass of the loop block:

    c_t = sigmoid(u_t . pool(z) + b_t),   t = k_min .. K-1
    k*  = min{t >= k_min : c_t < tau}, else K

``z`` is the loop block's output after pass 1 over the prompt (``LoopCausalLM.loop_output``), ``pool`` the
mean over the prompt's tokens concatenated with the last token's row, ``c_t`` the head's estimate that
running past depth t still lowers the request's loss (trained on a frozen backbone against per-depth loss
labels, ``simpleloop/train/depth_head.py``). The decision is made from the first ``chunked_prefill_size``
tokens of the prompt (its first prefill chunk); the prefill then resumes at pass 2 up to k*, and decoding
runs at k*.

A checkpoint carries a head as tensors ``depth_head.weight`` [K - k_min, 2 * hidden] and ``depth_head.bias``
[K - k_min] (fp32) and ``loop_config.depth_head = {input, pooling, tau, k_min, max_loops, window}`` in its
``config.json``. A head file of its own (``depth_head.safetensors``, the trainer's output) holds the same
tensors and its configuration in the file's metadata (key ``depth_head``); ``ServerArgs.depth_head`` loads
one in place of the checkpoint's (a head file, or a directory holding one: the trainer's export of a
checkpoint with its head, whose ``config.json`` declares the same configuration).

``window`` is the decision window the head was trained on (the training table's: features pooled over a
prompt's first ``window`` tokens); None when unknown. The engine decides on the first
``chunked_prefill_size`` tokens: ``window_mismatch`` says when the two differ.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass

import torch
from torch import nn

PREFIX = "depth_head."
HEAD_FILE = "depth_head.safetensors"
INPUTS = ("pass1",)  # the loop block's output after its first pass (the prelude output is not wired)
POOLINGS = ("mean+last",)


@dataclass(frozen=True)
class DepthHeadConfig:
    max_loops: int  # K: the deepest depth the head chooses
    k_min: int = 1  # the floor: no request runs shallower
    tau: float = 0.5  # stop at the first depth t whose continue-score c_t is below tau
    input: str = "pass1"
    pooling: str = "mean+last"
    window: int | None = None  # the decision window the head was trained on (tokens), None: not recorded

    def __post_init__(self) -> None:
        if self.input not in INPUTS:
            raise ValueError(f"depth head input {self.input!r}: one of {INPUTS}")
        if self.pooling not in POOLINGS:
            raise ValueError(f"depth head pooling {self.pooling!r}: one of {POOLINGS}")
        if not 1 <= self.k_min <= self.max_loops:
            raise ValueError(f"depth head: need 1 <= k_min ({self.k_min}) <= max_loops ({self.max_loops})")
        if not 0.0 <= self.tau <= 1.0:
            raise ValueError(f"depth head tau must lie in [0, 1], got {self.tau}")
        if self.window is not None and (isinstance(self.window, bool) or not isinstance(self.window, int)
                                        or self.window < 1):
            raise ValueError(f"depth head window must be a number of tokens >= 1, got {self.window!r}")

    @property
    def num_outputs(self) -> int:
        """One continue-score per depth t = k_min .. K-1."""
        return self.max_loops - self.k_min

    @property
    def decision_pass(self) -> int:
        """Passes of the loop block that run before the decision."""
        return 1

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["window"] is None:  # (not written when unset: a build before the field refuses fields it does not know)
            del d["window"]
        return d

    @classmethod
    def from_dict(cls, d: dict, max_loops: int | None = None) -> "DepthHeadConfig":
        d = dict(d)
        if "max_loops" not in d:
            if max_loops is None:
                raise ValueError("depth head config without max_loops")
            d["max_loops"] = max_loops
        known = {"max_loops", "k_min", "tau", "input", "pooling", "window"}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"depth head config: unknown fields {sorted(unknown)}")
        return cls(**d)


def pool_features(z: torch.Tensor, lens: list[int]) -> torch.Tensor:
    """[B, 2 * hidden] float32: per segment of ``z`` ([T, hidden], segments of ``lens`` consecutive rows),
    the mean of its rows and its last row. Each mean reads its own rows only (one reduction per segment,
    no atomics): a request's features read its own rows only. (Its rows themselves come from GEMMs and
    attention whose kernels may depend on the forward's size, so they can differ in the last bits with what
    else shares the forward, unless those kernels are batch-invariant.)"""
    rows, means, start = [], [], 0
    for n in lens:
        seg = z[start : start + n].float()
        means.append(seg.mean(0))
        rows.append(start + n - 1)
        start += n
    last = z[torch.tensor(rows, dtype=torch.long, device=z.device)].float()
    return torch.cat([torch.stack(means), last], dim=-1)


def window_mismatch(cfg: DepthHeadConfig, chunked_prefill_size: int) -> str | None:
    """Why the engine would pool other rows than the head was trained on (None: it would not): the head's decision
    window (``cfg.window``) against the engine's, the first ``chunked_prefill_size`` tokens of a prompt. Prompts
    longer than the shorter of the two get other features (another mean, another last row)."""
    if cfg.window is None or cfg.window == chunked_prefill_size:
        return None
    return (f"depth head: trained on decision windows of {cfg.window} tokens, but the engine decides on a prompt's "
            f"first {chunked_prefill_size} (chunked_prefill_size): prompts longer than "
            f"{min(cfg.window, chunked_prefill_size)} tokens are scored on other rows than in training "
            f"(start with --chunked-prefill-size {cfg.window} to match)")


def decide(scores: list[float], cfg: DepthHeadConfig, tau: float | None = None, cap: int | None = None) -> int:
    """k* = min{t >= k_min : c_t < tau}, else K (at most ``cap``, the engine's max_loops)."""
    tau = cfg.tau if tau is None else tau
    k = cfg.max_loops
    for j, c in enumerate(scores):
        if c < tau:
            k = cfg.k_min + j
            break
    return k if cap is None else min(k, cap)


class DepthHead(nn.Module):
    """The head's parameters (float32) and its forward: continue-scores [B, K - k_min] in (0, 1)."""

    def __init__(self, cfg: DepthHeadConfig, hidden_size: int, device: torch.device | str = "cpu"):
        super().__init__()
        self.cfg = cfg
        self.hidden_size = hidden_size
        n = cfg.num_outputs
        self.weight = nn.Parameter(torch.zeros(n, 2 * hidden_size, dtype=torch.float32, device=device),
                                   requires_grad=False)
        self.bias = nn.Parameter(torch.zeros(n, dtype=torch.float32, device=device), requires_grad=False)

    @torch.no_grad()
    def scores(self, z: torch.Tensor, lens: list[int]) -> torch.Tensor:
        if self.cfg.num_outputs == 0:
            return torch.empty(len(lens), 0, dtype=torch.float32, device=z.device)
        return torch.sigmoid(pool_features(z, lens) @ self.weight.t() + self.bias)

    def load_tensors(self, tensors: dict[str, torch.Tensor]) -> None:
        want = {PREFIX + "weight": self.weight, PREFIX + "bias": self.bias}
        missing = sorted(set(want) - set(tensors))
        extra = sorted(set(tensors) - set(want))
        if missing or extra:
            raise ValueError(f"depth head tensors: missing {missing}, unexpected {extra}")
        for name, p in want.items():
            t = tensors[name]
            if tuple(t.shape) != tuple(p.shape):
                raise ValueError(f"{name}: shape {tuple(t.shape)}, expected {tuple(p.shape)} "
                                 f"(K - k_min = {self.cfg.num_outputs}, hidden {self.hidden_size})")
            with torch.no_grad():
                p.copy_(t.to(torch.float32))

    def state_tensors(self) -> dict[str, torch.Tensor]:
        return {PREFIX + "weight": self.weight.detach().cpu().contiguous(),
                PREFIX + "bias": self.bias.detach().cpu().contiguous()}


# ------------------------------------------------------------------------- files
def save_head_file(path: str, head: DepthHead, extra: dict | None = None) -> None:
    """A self-contained head file: the tensors, the configuration in the metadata."""
    from safetensors.torch import save_file

    meta = {"format": "pt", "depth_head": json.dumps(head.cfg.to_dict()), "hidden_size": str(head.hidden_size)}
    if extra:
        meta["training"] = json.dumps(extra, default=str)
    save_file(head.state_tensors(), path, metadata=meta)


def read_head_file(path: str) -> tuple[DepthHeadConfig, dict[str, torch.Tensor]]:
    """A head's configuration and tensors from a head file, or from a directory holding ``depth_head.safetensors``.
    Its configuration is in the file's metadata; a ``depth_head.safetensors`` beside a ``config.json`` that declares
    ``loop_config.depth_head`` (a checkpoint exported with its head) is read with that declaration, which must then
    agree with the file's (an export written before heads carried their metadata has only the declaration)."""
    from safetensors import safe_open

    if os.path.isdir(path):
        path = os.path.join(path, HEAD_FILE)
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    own = DepthHeadConfig.from_dict(json.loads(meta["depth_head"])) if "depth_head" in meta else None
    declared, cfg_path = None, os.path.join(os.path.dirname(os.path.abspath(path)), "config.json")
    if os.path.basename(path) == HEAD_FILE and os.path.isfile(cfg_path):
        with open(cfg_path) as f:
            lc = json.load(f).get("loop_config")
        if isinstance(lc, dict) and lc.get("depth_head"):
            declared = DepthHeadConfig.from_dict(lc["depth_head"], lc.get("max_loops"))
    if own is None and declared is None:
        raise ValueError(f"{path}: no depth_head configuration in the file's metadata")
    if own is not None and declared is not None and own != declared:
        raise ValueError(f"{path}: its configuration {own.to_dict()} differs from the one {cfg_path} declares "
                         f"(loop_config.depth_head {declared.to_dict()})")
    return own or declared, tensors


def checkpoint_head_config(hf_config, default_max: int) -> DepthHeadConfig | None:
    """``loop_config.depth_head`` of a checkpoint's config, or None."""
    lc = hf_config.get("loop_config") or {}
    d = lc.get("depth_head") if isinstance(lc, dict) else None
    return None if not d else DepthHeadConfig.from_dict(d, default_max)
