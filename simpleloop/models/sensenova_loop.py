"""SenseTime SenseNova-Loop-9B (2026-11, Apache-2.0): a Qwen3.5-9B text backbone whose layers 4-27 run twice,
with two-stream mHC inside the loop (text path; the vision tower and the MTP layer are not loaded yet).

Reference: the checkpoint's ``modeling_sensenova_loop.py`` (read as data, never run by the engine; an offline
reference only) over HF transformers' native ``qwen3_5`` classes, which ``tests/test_sensenova.py`` drives as the
oracle. Parameter names follow the checkpoint (``model.language_model.*``, ``lm_head``).

* 32 layers, hidden 4096: every 4th a gated full-attention layer (16 query heads over 4 KV heads of 256; ``q_proj``
  rows interleave each head's query and gate; zero-centred q / k RMSNorm; rope on the first 64 dims, yarn x2 over
  262144 positions with attention factor 1 + 0.1 ln 2; the output times sigmoid(gate)), the others Gated DeltaNet
  (``layers/gated_delta.py``); SiLU MLP of 12288; zero-centred ("1 + w") RMSNorms.
* execution plan (``loop_settings``): layers 0-3 once, layers 4-27 ``eval_count`` (2) times, layers 28-31 once; every
  visit has its own KV (``per_loop``) and its own Gated DeltaNet state (``state`` slots per (layer, loop)).
* mHC (``mhc``, layers 4-27, 2 streams): each pass widens its input into 2 equal residual streams at layer 4 and
  hands on their mean after layer 27, so the loop state between passes is one [T, hidden] tensor. Before each
  sublayer an fp32 router reads the RMS-normalised streams: 2 read weights (sigmoid) give the sublayer's input,
  2 write weights (2 sigmoid) scale its output into each stream, and a 2 x 2 mixing matrix (Sinkhorn, 20 iterations
  in log space) mixes the streams: ``R <- mix . R + post x f(norm(pre . R))``.
* checkpoint tensors not used: ``mtp.*`` (one MTP layer, ``mtp.safetensors``), ``model.visual.*`` (the ViT; not wired
  yet), ``model.language_model.loop_gate.logits`` (the vendor's modeling file never reads it either).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from simpleloop.kernels import fused_kernels_enabled, has_triton, use_flashinfer, use_triton
from simpleloop.kernels.gemm import linear
from simpleloop.layers import rotary as R
from simpleloop.layers.attention import LoopAttention
from simpleloop.layers.basic import LMHead, SiluAndMul, VocabEmbedding
from simpleloop.layers.gated_delta import GatedDeltaNet, gdn_dims, state_slot_specs
from simpleloop.layers.linear import MergedColumnParallelLinear, RowParallelLinear
from simpleloop.loop.cache_layout import KVSlotSpec, bind_state_slots, build_layout
from simpleloop.loop.spec import PER_LOOP, LoopRuntime, LoopSpec
from simpleloop.models.base import LoopCausalLM
from simpleloop.utils.hf_config import HFConfig

MHC_EPS = 1e-6  # the router's RMS normalisation (the vendor's constant)


def text_config(config) -> HFConfig:
    tc = config.get("text_config")
    return HFConfig(tc) if isinstance(tc, dict) else config


def loop_settings(config) -> tuple[int, int, int]:
    """(start, end, passes) of the looped block, validated as the vendor's ``execution_plan`` does."""
    loop = config.get("loop_settings")
    tc = text_config(config)
    if not isinstance(loop, dict):
        raise ValueError("SenseNova-Loop needs loop_settings")
    n = tc.num_hidden_layers
    start, end, count = loop.get("start"), loop.get("end"), loop.get("eval_count")
    if not all(isinstance(x, int) for x in (start, end, count)) or not (0 <= start < end <= n and count >= 1):
        raise ValueError(f"invalid loop_settings {loop}")
    if loop.get("counts") != [count]:
        raise ValueError(f"loop_settings counts {loop.get('counts')}: only fixed-count checkpoints are supported")
    return start, end, count


def mhc_settings(config, start: int, end: int) -> dict | None:
    mhc = config.get("mhc")
    if mhc is None:
        return None
    s = dict(mhc)
    if (s.get("start"), s.get("end")) != (start, end):
        raise NotImplementedError(f"mhc over layers [{s.get('start')}, {s.get('end')}) other than the loop "
                                  f"[{start}, {end})")
    if s.get("streams") not in (2, 4) or not isinstance(s.get("iterations"), int) or s["iterations"] < 1:
        raise ValueError(f"invalid mhc settings {mhc}")
    s.setdefault("pre_scale", 1.0)
    s.setdefault("fixed_identity", False)
    return s


# ------------------------------------------------------------------------------------------------- layers
class GemmaRMSNorm(nn.Module):
    """Zero-centred RMSNorm (HF ``Qwen3_5RMSNorm``): ``norm(x.float()) * (1 + w.float())`` in x's dtype; with
    ``residual``, the fused "add then norm" (returns ``(norm(x + residual), x + residual)``; on the fused path both
    are written in place, as ``layers/basic.RMSNorm``)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * (1.0 + self.weight.float())).to(x.dtype)

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        if x.dim() == 2 and use_flashinfer(x):
            from flashinfer.norm import gemma_fused_add_rmsnorm, gemma_rmsnorm

            x = x.contiguous()
            if residual is None:
                return gemma_rmsnorm(x, self.weight, self.eps)
            residual = residual.contiguous()
            gemma_fused_add_rmsnorm(x, residual, self.weight, self.eps)
            return x, residual
        if residual is None:
            return self._norm(x)
        x = x + residual
        return self._norm(x), x


def yarn_parameters(rotary_dim: int, base: float, params: dict) -> tuple[torch.Tensor, float]:
    """(inv_freq float32, attention factor) of a yarn rope: HF transformers ``_compute_yarn_parameters``, with its
    float32 operations."""
    factor = params["factor"]
    orig = params["original_max_position_embeddings"]

    def get_mscale(scale, m=1.0):
        return 1.0 if scale <= 1 else 0.1 * m * math.log(scale) + 1.0

    attention = params.get("attention_factor")
    if attention is None:
        ms, ms_all = params.get("mscale"), params.get("mscale_all_dim")
        attention = float(get_mscale(factor, ms) / get_mscale(factor, ms_all)) if ms and ms_all else get_mscale(factor)
    beta_fast = params.get("beta_fast") or 32
    beta_slow = params.get("beta_slow") or 1

    def corr_dim(rot):
        return (rotary_dim * math.log(orig / (rot * 2 * math.pi))) / (2 * math.log(base))

    low, high = corr_dim(beta_fast), corr_dim(beta_slow)
    if params.get("truncate", True):
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, rotary_dim - 1)
    if low == high:
        high += 0.001
    pos_freqs = base ** (torch.arange(0, rotary_dim, 2).to(dtype=torch.float) / rotary_dim)
    extra, inter = 1.0 / pos_freqs, 1.0 / (factor * pos_freqs)
    ramp = torch.clamp((torch.arange(rotary_dim // 2, dtype=torch.float32) - low) / (high - low), 0, 1)
    keep = 1 - ramp
    return inter * (1 - keep) + extra * keep, float(attention)


class YarnRotaryEmbedding(R.RotaryEmbedding):
    """Neox rope over the first ``rotary_dim`` dims with yarn frequencies; cos / sin (and the fused kernels' table)
    carry the attention factor, as HF multiplies them."""

    def __init__(self, head_dim: int, rotary_dim: int, base: float, params: dict):
        nn.Module.__init__(self)
        self.head_dim, self.rotary_dim, self.is_neox_style = head_dim, rotary_dim, True
        inv_freq, self.mscale = yarn_parameters(rotary_dim, base, params)
        self._table_key = ("rope_table_yarn", True, tuple(inv_freq.tolist()), self.mscale)
        self.register_buffer("inv_freq", inv_freq.to(torch.empty(0).device), persistent=False)
        self._cache_key = ("rope", R.freq_id(self._table_key))  # (the frequencies and the attention factor)

    def _cos_sin(self, positions: torch.Tensor, scratch: dict | None):
        if scratch is not None and self._cache_key in scratch:
            return scratch[self._cache_key]
        freqs = positions.float()[:, None] * self.inv_freq.to(positions.device)[None, :]
        cos_sin = (freqs.cos() * self.mscale, freqs.sin() * self.mscale)
        if scratch is not None:
            scratch[self._cache_key] = cos_sin
        return cos_sin

    def _cos_sin_table(self, device: torch.device) -> torch.Tensor:
        key = (*self._table_key, R._MAX_POSITIONS, str(device))
        table = R._COS_SIN_TABLES.get(key)
        if table is None:
            t = torch.arange(R._MAX_POSITIONS, dtype=torch.float32, device=device)
            freqs = t[:, None] * self.inv_freq.to(device)[None, :]
            table = torch.cat([freqs.cos() * self.mscale, freqs.sin() * self.mscale], dim=-1).contiguous()
            R._COS_SIN_TABLES[key] = table
        return table


def rope_from_text_config(tc, head_dim: int) -> R.RotaryEmbedding:
    params = dict(tc.get("rope_parameters") or {})
    base = params.get("rope_theta", tc.get("rope_theta", 10000.0))
    partial = params.get("partial_rotary_factor", tc.get("partial_rotary_factor", 1.0))
    rotary_dim = int(head_dim * partial)
    if params.get("rope_type", "default") == "yarn":
        return YarnRotaryEmbedding(head_dim, rotary_dim, base, params)
    return R.RotaryEmbedding(head_dim, rotary_dim=rotary_dim, base=base, scaling=params or None)


class SNAttention(nn.Module):
    """Gated full attention (HF ``Qwen3_5Attention``); ``qkv_proj`` packs ``q_proj`` (each head's query and gate
    rows), ``k_proj`` and ``v_proj``."""

    def __init__(self, tc, layer_id: int):
        super().__init__()
        if not tc.get("attn_output_gate", True):
            raise NotImplementedError("SenseNova-Loop attention without the output gate")
        h, hkv = tc.num_attention_heads, tc.num_key_value_heads
        d = self.head_dim = tc.get("head_dim") or tc.hidden_size // h
        self.num_heads, self.num_kv_heads = h, hkv
        bias = bool(tc.get("attention_bias", False))
        self.qkv_proj = MergedColumnParallelLinear(tc.hidden_size, [2 * h * d, hkv * d, hkv * d], bias=bias)
        self.o_proj = RowParallelLinear(h * d, tc.hidden_size, bias=bias)
        self.q_norm = GemmaRMSNorm(d, tc.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(d, tc.rms_norm_eps)
        self.rotary_emb = rope_from_text_config(tc, d)
        self.attn = LoopAttention(layer_id, h, hkv, d, d**-0.5)

    def forward(self, positions, x, fb, loop_idx):
        h, hkv, d = self.num_heads, self.num_kv_heads, self.head_dim
        qkv = self.qkv_proj(x)
        t = qkv.shape[0]
        qg = qkv[:, : 2 * h * d].view(t, h, 2 * d)
        k = qkv[:, 2 * h * d : (2 * h + hkv) * d]
        v = qkv[:, (2 * h + hkv) * d :]
        q = self.q_norm(qg[..., :d].reshape(t * h, d)).view(t, h * d)
        k = self.k_norm(k.reshape(t * hkv, d)).view(t, hkv * d)
        a = self.attn(q, k, v, fb, loop_idx, rope=self.rotary_emb, positions=positions, q_owned=True)
        return self.o_proj(a * torch.sigmoid(qg[..., d:].reshape(t, h * d)))


class SNMLP(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(tc.hidden_size, [tc.intermediate_size] * 2)
        self.down_proj = RowParallelLinear(tc.intermediate_size, tc.hidden_size)
        self.act_fn = SiluAndMul()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_up_proj(x)))


def sinkhorn(logits: torch.Tensor, iterations: int) -> torch.Tensor:
    """The vendor's log-space Sinkhorn over the last two dims (float32)."""
    logits = logits.float()
    for _ in range(iterations):
        logits = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
        logits = logits - torch.logsumexp(logits, dim=-2, keepdim=True)
    return logits.exp()


class MHCRouter(nn.Module):
    """The vendor's ``MHCRouter`` (float32 parameters): from the streams R [T, s, D], the sublayer input
    ``pre . R`` (R's dtype), the write weights ``post`` [T, s] and the mixing matrix ``mix`` [T, s, s] (float32)."""

    def __init__(self, hidden: int, settings: dict):
        super().__init__()
        s = self.streams = settings["streams"]
        self.iterations = settings["iterations"]
        self.fixed_identity = bool(settings["fixed_identity"])
        self.pre_scale = float(settings.get("pre_scale", 1.0))
        out = 2 * s + (0 if self.fixed_identity else s * s)
        self.weight = nn.Parameter(torch.zeros(out, s * hidden, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(out, dtype=torch.float32))

    def fused_ok(self, r: torch.Tensor) -> bool:
        """Whether the Triton kernels (``kernels/mhc_triton.py``: route + the sublayer's input norm, merge) take it."""
        return (use_triton(r) and self.streams == 2 and not self.fixed_identity and self.pre_scale == 1.0
                and r.is_contiguous())

    def forward(self, r: torch.Tensor):
        s = self.streams
        flat = r.flatten(-2).float()
        normalized = flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + MHC_EPS)
        logits = F.linear(normalized, self.weight, self.bias)
        pre = logits[..., :s].sigmoid()
        post = 2 * logits[..., s : 2 * s].sigmoid()
        if self.fixed_identity:
            mix = torch.eye(s, device=r.device, dtype=torch.float32).expand(*flat.shape[:-1], s, s)
        else:
            mix = sinkhorn(logits[..., 2 * s :].unflatten(-1, (s, s)), self.iterations)
        branch = torch.matmul(pre.to(r.dtype).unsqueeze(-2), r).squeeze(-2)
        if self.pre_scale != 1.0:
            branch = branch * self.pre_scale
        return branch, post, mix


def mhc_merge(r: torch.Tensor, branch: torch.Tensor, post: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
    """The vendor's ``MHCRouter.merge``: ``mix . R + post x branch`` in R's dtype."""
    mixed = torch.matmul(mix.to(r.dtype), r)
    return mixed + post.to(branch.dtype).unsqueeze(-1) * branch.unsqueeze(-2)


class SNDecoderLayer(nn.Module):
    def __init__(self, tc, layer_id: int, mhc: dict | None):
        super().__init__()
        self.linear = tc.layer_types[layer_id] == "linear_attention"
        if self.linear:
            self.linear_attn = GatedDeltaNet(tc, layer_id)
        else:
            self.self_attn = SNAttention(tc, layer_id)
        self.mlp = SNMLP(tc)
        self.input_layernorm = GemmaRMSNorm(tc.hidden_size, tc.rms_norm_eps)
        self.post_attention_layernorm = GemmaRMSNorm(tc.hidden_size, tc.rms_norm_eps)
        if mhc is not None:
            self.mhc_attn = MHCRouter(tc.hidden_size, mhc)
            self.mhc_ffn = MHCRouter(tc.hidden_size, mhc)

    def mixer(self, positions, x, fb, loop_idx):
        if self.linear:
            return self.linear_attn(x, fb, loop_idx)
        return self.self_attn(positions, x, fb, loop_idx)

    def forward(self, positions, h, residual, fb, loop_idx: int = 0):
        """A plain pre-norm layer on the (delta, residual) pair: returns (MLP output, residual)."""
        if residual is None:
            residual, x = h, self.input_layernorm(h)
        else:
            x, residual = self.input_layernorm(h, residual)
        a = self.mixer(positions, x, fb, loop_idx)
        x, residual = self.post_attention_layernorm(a, residual)
        return self.mlp(x), residual

    def forward_mhc(self, positions, r, fb, loop_idx: int):
        """An mHC layer on the streams r [T, s, D]: returns the new streams."""
        if self.mhc_attn.fused_ok(r):
            from simpleloop.kernels import mhc_triton as M

            x, post, mix = M.route(r, self.mhc_attn, self.input_layernorm)
            r = M.merge(r, self.mixer(positions, x, fb, loop_idx), post, mix)
            x, post, mix = M.route(r, self.mhc_ffn, self.post_attention_layernorm)
            return M.merge(r, self.mlp(x), post, mix)
        branch, post, mix = self.mhc_attn(r)
        y = self.mixer(positions, self.input_layernorm(branch), fb, loop_idx)
        r = mhc_merge(r, y, post, mix)
        branch, post, mix = self.mhc_ffn(r)
        y = self.mlp(self.post_attention_layernorm(branch))
        return mhc_merge(r, y, post, mix)


class SNTextModel(nn.Module):
    def __init__(self, tc, loop: tuple[int, int], mhc: dict | None):
        super().__init__()
        self.embed_tokens = VocabEmbedding(tc.vocab_size, tc.hidden_size)
        a, b = loop
        self.layers = nn.ModuleList([SNDecoderLayer(tc, i, mhc if a <= i < b else None)
                                     for i in range(tc.num_hidden_layers)])
        self.norm = GemmaRMSNorm(tc.hidden_size, tc.rms_norm_eps)


# ------------------------------------------------------------------------------------------------- model
class SenseNovaLoopForConditionalGeneration(LoopCausalLM):
    # a Gated DeltaNet state row is ~2 MiB per layer visit: kept at each request's last positions only
    sparse_state_rows_only = True

    @property
    def supports_cuda_graph(self) -> bool:
        # the PyTorch reference of the Gated DeltaNet reads request lengths on the host; only the Triton kernels are
        # capturable
        return fused_kernels_enabled() and has_triton()

    @property
    def attention_backend(self) -> str | None:
        # its state rows need token-level KV rows (page size 1): FlashInfer's kernels on CUDA rather than the trtllm
        # default's 64-token pages; elsewhere the default rule (``torch_native``)
        w = self.lm_head.weight
        if w.device.type == "cuda" and w.dtype in (torch.float16, torch.bfloat16):
            from simpleloop.kernels import has_flashinfer

            if has_flashinfer():
                return "flashinfer"
        return None

    @classmethod
    def get_loop_spec(cls, config) -> LoopSpec:
        _, _, count = loop_settings(config)
        return LoopSpec.fixed(count, (PER_LOOP,))

    def __init__(self, config, runtime: LoopRuntime):
        super().__init__(config, runtime)
        tc = self.tc = text_config(config)
        self.logits_size = self.input_vocab_size = tc.vocab_size  # (the config's top level has no vocab_size)
        self.loop_start, self.loop_end, _ = loop_settings(config)
        self.mhc = mhc_settings(config, self.loop_start, self.loop_end)
        types = tc.layer_types
        if len(types) != tc.num_hidden_layers or set(types) - {"full_attention", "linear_attention"}:
            raise ValueError(f"unexpected layer_types {types}")
        if tc.get("mlp_only_layers"):
            raise NotImplementedError("mlp_only_layers")
        self.model = nn.Module()
        self.model.language_model = SNTextModel(tc, (self.loop_start, self.loop_end), self.mhc)
        self.lm_head = LMHead(tc.vocab_size, tc.hidden_size)
        layers = self.model.language_model.layers
        kv_slots = {i: KVSlotSpec(l.self_attn.num_kv_heads, l.self_attn.head_dim)
                    for i, l in enumerate(layers) if not l.linear}
        looped = range(self.loop_start, self.loop_end)
        self.cache_layout = build_layout(runtime.kv_policy, kv_slots, looped, runtime.max_loops)
        specs = state_slot_specs(gdn_dims(tc))
        bind_state_slots(self.cache_layout, {i: specs for i, l in enumerate(layers) if l.linear}, looped,
                         runtime.max_loops)

    # -------------------------------------------------------------------------------------- loop program
    def embed(self, input_ids, fb):
        return {"h": self.model.language_model.embed_tokens(input_ids)}

    def prelude(self, state, fb):
        h, residual = state["h"], None
        for layer in self.model.language_model.layers[: self.loop_start]:
            h, residual = layer(fb.positions, h, residual, fb)
        return {"h": h if residual is None else h + residual}

    def loop_step(self, state, loop_idx, fb):
        h = state["h"]
        layers = self.model.language_model.layers[self.loop_start : self.loop_end]
        if self.mhc is None:
            x, residual = h, None
            for layer in layers:
                x, residual = layer(fb.positions, x, residual, fb, loop_idx)
            return {"h": x + residual}
        r = h.unsqueeze(1).expand(-1, self.mhc["streams"], -1).contiguous()
        for layer in layers:
            r = layer.forward_mhc(fb.positions, r, fb, loop_idx)
        return {"h": r.float().mean(1).to(h.dtype)}

    def loop_output(self, state):
        return state["h"]

    def coda(self, state, fb):
        lm = self.model.language_model
        h, residual = state["h"], None
        for layer in lm.layers[self.loop_end :]:
            h, residual = layer(fb.positions, h, residual, fb)
        if residual is None:
            return lm.norm(h)
        return lm.norm(h, residual)[0]

    def compute_logits(self, hidden):
        return linear(hidden, self.lm_head.weight)

    # -------------------------------------------------------------------------------------------- weights
    stacked_params = [
        (".qkv_proj.", ".q_proj.", 0),
        (".qkv_proj.", ".k_proj.", 1),
        (".qkv_proj.", ".v_proj.", 2),
        (".gate_up_proj.", ".gate_proj.", 0),
        (".gate_up_proj.", ".up_proj.", 1),
        *GatedDeltaNet.STACKED,
    ]
    # not loaded: the MTP layer, the vision tower (not wired yet), and the loop gate the vendor's code never reads
    SKIPPED = ("mtp.", "model.visual.", "model.language_model.loop_gate.")

    def remap_weight_name(self, name: str) -> str | None:
        return None if name.startswith(self.SKIPPED) else name

    @torch.no_grad()
    def init_dummy_weights(self, seed: int = 0) -> None:
        super().init_dummy_weights(seed)
        for m in self.modules():
            if isinstance(m, GemmaRMSNorm):
                m.weight.zero_()  # (zero-centred: 1 + w)
