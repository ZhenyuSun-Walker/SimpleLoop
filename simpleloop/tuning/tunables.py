"""The settings a tuner may choose, with their candidates on a given machine and model.

A tunable is driven through a switch that exists today: a server argument (``arg``), an
environment variable read by a kernel module (``env``), or, for a constant that has no switch yet,
a module attribute set before the engine is built (``override``: measurement only, such a
setting "needs a hook" before a profile may carry it into serving).

Only choices that are exact with respect to each other are listed: the same bits, or the same
operations in another order (what the engine's own tests allow between its paths). ``exact_on``
names the compute capabilities a choice was validated on where that depends on the architecture.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

DENSE = ("ouro", "dory", "nanbeige", "iquest")


def _major(env: dict) -> int:
    return ((env.get("gpu") or {}).get("capability") or [0])[0]


@dataclass(frozen=True)
class Tunable:
    name: str
    kind: str  # "arg" | "env" | "override"
    target: str  # server argument, environment variable, or "module:ATTRIBUTE"
    candidates: Callable[[dict, str], list]  # (environment, model family) -> values, the default first
    families: tuple = DENSE + ("inkling",)
    majors: tuple = (9, 10)  # compute capability majors the switch exists on
    workload: str = "fixed"  # which measurement shows it: "fixed" (decode steps, prefill) or "online"
    decided_by: str = "measured"  # "static" (a fact of the machine), "measured", "objective" (load / goal)
    exact_on: tuple | None = None  # majors on which every candidate is exact (None: all)
    note: str = ""
    needs: Callable[[dict], bool] = field(default=lambda env: True)

    def applies(self, env: dict, fam: str | None) -> bool:
        major = _major(env)
        if fam not in self.families or major not in self.majors or not self.needs(env):
            return False
        return self.exact_on is None or major in self.exact_on

    @property
    def needs_hook(self) -> bool:
        return self.kind == "override"


def _backends(env: dict, fam: str) -> list:
    libs = env.get("libs") or {}
    if _major(env) == 10 and libs.get("has_trtllm_gen"):
        out = ["trtllm", "flashinfer"]
    else:
        out = ["flashinfer"] + (["fa3"] if libs.get("fa3") else [])
    return out + (["fa4"] if libs.get("fa4") else [])


def _const(*values) -> Callable[[dict, str], list]:
    return lambda env, fam: list(values)


REGISTRY: tuple[Tunable, ...] = (
    # ---- every model ----
    Tunable("attention_backend", "arg", "attention_backend", _backends, families=DENSE,
            note="today: trtllm-gen over 64-token pages where it exists (sm_100), FlashInfer over 1-token pages elsewhere"),
    Tunable("page_size", "arg", "page_size", _const(64, 32, 128), families=DENSE, majors=(10,),
            needs=lambda env: (env.get("libs") or {}).get("has_trtllm_gen", False),
            note="trtllm-gen pages; also the prefix cache's granularity (a hit recomputes its last page)"),
    Tunable("small_m_gemm", "env", "SIMPLELOOP_SMALL_M_GEMM", _const("1", "0"),
            note="per-shape choice among cuBLAS and FlashInfer's low-M kernels, itself timed at first use"),
    Tunable("small_m_gemm_max_m", "override", "simpleloop.kernels.gemm:MAX_M", _const(32, 16, 64),
            note="largest decode batch whose GEMMs are tuned per shape"),
    Tunable("prefill_graph", "arg", "disable_prefill_graph", _const(False, True),
            note="single-request prefill graphs"),
    Tunable("chunked_prefill_size", "arg", "chunked_prefill_size", _const(8192, 4096, 16384), decided_by="objective",
            note="tokens per prefill forward: throughput of a backlog against the stall of one forward (fork dense: "
                 "16384 where a compute-bound forward runs at the power cap, B200)"),
    # ---- Ouro ----
    Tunable("sandwich_norm", "env", "SIMPLELOOP_SANDWICH_NORM", _const("1", "0"), families=("ouro",),
            note="one Triton kernel for norm + add + norm instead of FlashInfer's two"),
    Tunable("sandwich_norm_max_rows", "override", "simpleloop.layers.basic:SANDWICH_MAX_ROWS", _const(32, 8, 16, 64, 128),
            families=("ouro",), note="rows up to which the one-kernel form is used (32: tuned on B200)"),
    # ---- Inkling 2 Mini ----
    Tunable("split3", "env", "SIMPLELOOP_SPLIT3", _const("1", "0"), families=("inkling",),
            note="fp32 router / message GEMMs as three bf16 terms on tensor cores, or cuBLAS"),
    Tunable("conv_mix", "env", "SIMPLELOOP_CONV_MIX", _const("1", "0"), families=("inkling",),
            note="fused conv + AttnRes CUDA kernel (from 512 tokens)"),
    Tunable("conv_mix_pdl", "env", "SIMPLELOOP_CONV_MIX_PDL", _const("0", "1"), families=("inkling",),
            note="PDL for the fused conv kernel (B200 prefill: 1% slower)"),
    Tunable("conv_mix_min_tokens", "override", "simpleloop.kernels.conv_mix:FUSED_MIN_TOKENS", _const(512, 256, 1024),
            families=("inkling",), note="tokens from which the fused conv kernel replaces the two Triton ones"),
    Tunable("tma_prefill", "env", "SIMPLELOOP_TMA_PREFILL", _const("1", "0"), families=("inkling",),
            note="prefill attention through TMA, or the pointer kernel"),
    Tunable("bias_prefetch", "env", "SIMPLELOOP_BIAS_PREFETCH", _const("8", "0", "4", "16"), families=("inkling",),
            majors=(10,), note="key blocks the bias rows are prefetched ahead"),
    Tunable("trtllm_moe", "env", "SIMPLELOOP_TRTLLM_MOE", _const("1", "0"), families=("inkling",), majors=(10,),
            note="TRT-LLM-gen expert GEMMs, or the Triton ones"),
    Tunable("fused_route", "env", "SIMPLELOOP_FUSED_ROUTE", _const("1", "0"), families=("inkling",), majors=(10,),
            note="MoE routing of up to 64 tokens as one launch"),
    Tunable("pdl_preload", "env", "SIMPLELOOP_PDL_PRELOAD", _const("1", "0"), families=("inkling",), majors=(10,),
            exact_on=(10,), note="loads before the PDL wait: bit-identical on sm_100; on sm_90 only the exact subset runs (triton_ops.PRELOAD_SM90: fma contraction differs for the rest), not offered to the tuner there"),
    Tunable("soft_e2m1", "env", "SIMPLELOOP_SOFT_E2M1", _const("0", "1"), families=("inkling",), majors=(10,),
            note="software or hardware E2M1 rounding in the quantizers"),
    Tunable("hopper_nib4", "env", "SIMPLELOOP_HOPPER_NIB4", _const("only", "1", "0"), families=("inkling",), majors=(9,),
            note="4-bit expert stream alone, with the byte codes for prefill, or byte codes only (memory against speed)"),
    Tunable("hopper_c8", "env", "SIMPLELOOP_HOPPER_C8", _const("only", "1", "0"), families=("inkling",), majors=(9,),
            note="MXFP8 experts on the CUDA byte-code GEMMs alone, beside the Triton copy, or Triton only "
                 "(bit-identical, NaN codes aside)"),
    Tunable("hopper_pack4", "env", "SIMPLELOOP_HOPPER_PACK4", _const("0", "1"), families=("inkling",), majors=(9,),
            decided_by="objective", note="4 bits per code in the Triton GEMMs: 10 GiB for 9-16% of small-batch speed"),
    # ---- scheduling: what serves a load best depends on the machine's headroom ----
    Tunable("prefill_side_stream", "arg", "prefill_side_stream", lambda env, fam: [_major(env) >= 10, _major(env) < 10],
            families=("ouro", "dory", "nanbeige"), workload="online",
            note="today by compute capability: on for 10.0 or newer"),
    Tunable("prefill_side_max_running", "arg", "prefill_side_max_running", _const(32, 16, 64),
            families=("ouro", "dory", "nanbeige"), workload="online",
            note="decoding requests up to which a prompt runs beside the decode step"),
    Tunable("prefill_interleave_waiting", "arg", "prefill_interleave_waiting", _const(4, 0, 2, 8), workload="online",
            decided_by="objective", note="waiting requests up to which prefills take one request between decode steps"),
    Tunable("prefill_drain_tokens", "arg", "prefill_drain_tokens", _const(4096, 0, 8192), workload="online",
            decided_by="objective", note="tokens a prefill slot takes from a deeper queue"),
)


def applicable(env: dict, fam: str | None, workload: str | None = None, only: list[str] | None = None) -> list[Tunable]:
    out = [t for t in REGISTRY if t.applies(env, fam) and (workload is None or t.workload == workload)]
    if only:
        unknown = set(only) - {t.name for t in REGISTRY}
        if unknown:
            raise ValueError(f"unknown tunables {sorted(unknown)}; known: {[t.name for t in REGISTRY]}")
        out = [t for t in out if t.name in only]
    return out


def as_settings(choices: dict) -> dict:
    """{tunable name: value} -> {"args": ..., "env": ..., "overrides": ...} for a profile or a measurement."""
    by_name = {t.name: t for t in REGISTRY}
    out: dict = {"args": {}, "env": {}, "overrides": {}}
    for name, value in choices.items():
        t = by_name[name]
        out[{"arg": "args", "env": "env", "override": "overrides"}[t.kind]][t.target] = value
    return out
