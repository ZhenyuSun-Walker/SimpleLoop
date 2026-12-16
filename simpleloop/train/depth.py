"""Depth policies: how many loop iterations each training micro-batch runs.

A policy maps ``(step, micro)`` to a depth with a generator seeded by ``(seed, step, micro)`` only, so
every data-parallel rank draws the same depth for the same micro-batch without communicating (no load
imbalance, no rank waiting in a collective for another one's extra loop: Huginn, Dory and
Megatron #9077 do the same), and a resumed run draws what the uninterrupted one would have.

Built in: ``fixed(R)``, ``uniform(lo, hi)`` (Dory, ELR), ``categorical({R: p})`` (TML's 1:2:6:2:1),
``poisson_lognormal(mean)`` (Huginn), ``curriculum`` (the probability of looping at all ramps from 0 to 1
over ``ramp_steps``, then a draw), ``schedule`` (piecewise in steps: e.g. a fixed depth first, then mixed
depths; ELR, arXiv 2610.14252) and ``rank_override`` (elastic-depth training, ELR arXiv 2610.12582 §3.2 /
§6.4: on top of the synchronized draw, a rotating fraction ``f`` of the data-parallel ranks runs depth
``k`` (1) on every micro-batch of the step, so the served depth 1 stays trained; with one rank the
rotation runs over the step's micro-batches instead). An override is the one place ranks run different
depths in a step: the FSDP2 wiring (``trainer.py``) does one all-gather and one reduce-scatter per unit
and step whatever each rank's depth, and reduces zero gradients for parameters a rank did not reach.

Adaptive methods plug in by subclassing ``DepthPolicy``: ``sample`` may read the step, the micro-batch
and the rank, and ``observe`` receives each step's metrics (losses per exit, ...) on every rank;
whatever a policy decides from them must be the same on every rank (the metrics passed in are
all-reduced).

Spec strings for the CLI: ``fixed:2``, ``uniform:1-4``, ``categorical:1=0.1,2=0.6,3=0.3``,
``poisson_lognormal:mean=4,max=8``, ``curriculum:ramp=300,then=1=0.1,2=0.6,3=0.3``,
``schedule:fixed:2@300;uniform:2-3`` (each piece but the last runs until its step); the override is
``TrainConfig.depth_override = (k, f)`` (CLI ``--depth-override 1:0.125``).
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np


class DepthPolicy:
    """Base class: ``sample(step, micro, rank, world, accum) -> depth``. A synchronized policy reads only
    ``step`` and ``micro`` (the same depth on every rank); ``RankOverride`` reads the rank too."""

    max_depth: int = 1
    min_depth: int = 1

    def sample(self, step: int, micro: int, rank: int = 0, world: int = 1, accum: int = 1) -> int:
        raise NotImplementedError

    def observe(self, step: int, metrics: dict) -> None:
        """Called after every optimizer step with the step's (rank-averaged) metrics."""

    def describe(self) -> dict:
        return {"policy": type(self).__name__}


def _rng(seed: int, step: int, micro: int) -> np.random.Generator:
    return np.random.default_rng([seed & 0xFFFFFFFF, step, micro])


class Fixed(DepthPolicy):
    def __init__(self, depth: int):
        if depth < 1:
            raise ValueError("depth must be >= 1")
        self.depth = self.max_depth = self.min_depth = int(depth)

    def sample(self, step, micro, rank=0, world=1, accum=1):
        return self.depth

    def describe(self):
        return {"policy": "fixed", "depth": self.depth}


class Categorical(DepthPolicy):
    def __init__(self, probs: dict[int, float], seed: int = 0):
        if not probs or min(probs) < 1 or any(p < 0 for p in probs.values()) or sum(probs.values()) <= 0:
            raise ValueError(f"bad depth distribution {probs}")
        self.depths = sorted(int(d) for d in probs)
        total = float(sum(probs.values()))
        self.p = np.array([probs[d] / total for d in self.depths])
        self.seed = seed
        self.max_depth = max(self.depths)
        self.min_depth = min(d for d, p in zip(self.depths, self.p) if p > 0)

    def sample(self, step, micro, rank=0, world=1, accum=1):
        return int(self.depths[_rng(self.seed, step, micro).choice(len(self.depths), p=self.p)])

    def describe(self):
        return {"policy": "categorical", "probs": dict(zip(self.depths, self.p.round(6).tolist())), "seed": self.seed}


class Uniform(Categorical):
    def __init__(self, lo: int, hi: int, seed: int = 0):
        super().__init__({d: 1.0 for d in range(lo, hi + 1)}, seed)
        self.lo, self.hi = lo, hi

    def describe(self):
        return {"policy": "uniform", "lo": self.lo, "hi": self.hi, "seed": self.seed}


class Curriculum(DepthPolicy):
    """Loop with probability ``min(1, step / ramp_steps)`` (else depth ``base``), drawing the depth from
    ``then`` when looping. ``ramp_steps=0``: ``then`` from the first step."""

    def __init__(self, ramp_steps: int, then: DepthPolicy, base: int = 1, seed: int = 0):
        self.ramp_steps, self.then, self.base, self.seed = int(ramp_steps), then, int(base), seed
        self.max_depth = max(then.max_depth, self.base)
        self.min_depth = min(then.min_depth, self.base)

    def loop_probability(self, step: int) -> float:
        return 1.0 if self.ramp_steps <= 0 else min(1.0, step / self.ramp_steps)

    def sample(self, step, micro, rank=0, world=1, accum=1):
        p = self.loop_probability(step)
        if p < 1.0 and _rng(self.seed + 7919, step, micro).random() >= p:
            return self.base
        return self.then.sample(step, micro, rank, world, accum)

    def describe(self):
        return {"policy": "curriculum", "ramp_steps": self.ramp_steps, "base": self.base, "then": self.then.describe()}


class PoissonLogNormal(DepthPolicy):
    """Huginn's draw (arXiv 2502.05171 §3): tau ~ Normal(log(mean) - sigma^2 / 2, sigma), depth =
    1 + Poisson(exp(tau)), at most ``max_depth``."""

    def __init__(self, mean: float, sigma: float = 0.5, max_depth: int = 32, seed: int = 0):
        self.mean, self.sigma, self.max_depth, self.seed = float(mean), float(sigma), int(max_depth), seed

    def sample(self, step, micro, rank=0, world=1, accum=1):
        g = _rng(self.seed, step, micro)
        tau = g.lognormal(np.log(self.mean) - self.sigma**2 / 2, self.sigma)
        return int(min(1 + g.poisson(tau), self.max_depth))

    def describe(self):
        return {"policy": "poisson_lognormal", "mean": self.mean, "sigma": self.sigma, "max": self.max_depth}


class Schedule(DepthPolicy):
    """Piecewise in optimizer steps: ``pieces = [(policy, until_step), ..., (policy, None)]``."""

    def __init__(self, pieces: list[tuple[DepthPolicy, int | None]]):
        if not pieces or pieces[-1][1] is not None:
            raise ValueError("the last piece of a schedule runs to the end (until=None)")
        self.pieces = pieces
        self.max_depth = max(p.max_depth for p, _ in pieces)
        self.min_depth = min(p.min_depth for p, _ in pieces)

    def policy_at(self, step: int) -> DepthPolicy:
        return next(p for p, until in self.pieces if until is None or step < until)

    def sample(self, step, micro, rank=0, world=1, accum=1):
        return self.policy_at(step).sample(step, micro, rank, world, accum)

    def describe(self):
        return {"policy": "schedule", "pieces": [{"until": u, **p.describe()} for p, u in self.pieces]}


class RankOverride(DepthPolicy):
    """``base``'s synchronized draw, except that a fraction ``f`` of the micro-batches runs depth ``k``.

    The units are the step's micro-batches on every rank (``world x accum``; unit ``micro * world + rank``).
    Over the run, the steps get ``floor((step + 1) f units) - floor(step f units)`` overrides each (evenly
    spread: exactly ``f`` overall, per step ``floor`` or ``ceil`` of ``f x units``), and the n-th override
    of the run goes to unit ``n mod units``, so that every rank takes its turn (ELR's rotating one-loop
    ranks, f = 0.10-0.15). On one GPU without accumulation that is one step in 1/f at depth ``k``."""

    def __init__(self, base: DepthPolicy, k: int = 1, f: float = 0.125):
        if not 0 < f < 1:
            raise ValueError(f"override fraction must be in (0, 1), got {f}")
        self.base, self.k, self.f = base, int(k), float(f)
        self._frac = Fraction(f).limit_denominator(1 << 16)
        self.max_depth = max(base.max_depth, self.k)
        self.min_depth = min(base.min_depth, self.k)

    def overridden(self, step: int, unit: int, units: int) -> bool:
        first = math.floor(step * units * self._frac)  # overrides of the run before this step
        count = math.floor((step + 1) * units * self._frac) - first  # (<= units)
        return (unit - first) % units < count

    def sample(self, step, micro, rank=0, world=1, accum=1):
        if self.overridden(step, micro * world + rank, world * accum):
            return self.k
        return self.base.sample(step, micro, rank, world, accum)

    def describe(self):
        return {"policy": "rank_override", "k": self.k, "f": self.f, "base": self.base.describe()}


def _probs(text: str) -> dict[int, float]:
    return {int(k): float(v) for k, v in (kv.split("=") for kv in text.split(","))}


class DepthSampler:
    """Constructors of the built-in policies (``training.md``'s interface)."""

    fixed = staticmethod(Fixed)
    uniform = staticmethod(Uniform)
    categorical = staticmethod(Categorical)
    curriculum = staticmethod(Curriculum)
    poisson_lognormal = staticmethod(PoissonLogNormal)
    schedule = staticmethod(Schedule)
    rank_override = staticmethod(RankOverride)

    @staticmethod
    def parse(spec: str, seed: int = 0) -> DepthPolicy:
        kind, _, arg = spec.partition(":")
        if kind == "fixed":
            return Fixed(int(arg))
        if kind == "uniform":
            lo, hi = arg.split("-")
            return Uniform(int(lo), int(hi), seed)
        if kind == "categorical":
            return Categorical(_probs(arg), seed)
        if kind == "poisson_lognormal":
            kw = dict(kv.split("=") for kv in arg.split(","))
            return PoissonLogNormal(float(kw["mean"]), float(kw.get("sigma", 0.5)), int(kw.get("max", 32)), seed)
        if kind == "schedule":
            pieces = []
            for part in arg.split(";"):
                spec_, _, until = part.rpartition("@") if "@" in part else (part, "", "")
                pieces.append((DepthSampler.parse(spec_, seed), int(until) if until else None))
            return Schedule(pieces)
        if kind == "curriculum":
            ramp, then = arg.split(",then=", 1)
            if not ramp.startswith("ramp="):
                raise ValueError(f"curriculum spec {spec!r}: curriculum:ramp=N,then=<categorical probs>")
            return Curriculum(int(ramp[5:]), Categorical(_probs(then), seed), seed=seed)
        raise ValueError(f"unknown depth policy {spec!r} (fixed:R, uniform:LO-HI, categorical:R=P,..., "
                         "poisson_lognormal:mean=M[,sigma=S,max=K], curriculum:ramp=N,then=R=P,..., "
                         "schedule:SPEC@STEP;...;SPEC)")
