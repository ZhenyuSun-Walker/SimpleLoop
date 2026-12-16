"""IQuest-Coder-V1-*-Loop (IQuestLab, 2025-12): Parallel-Loop-Transformer style.

Reference: vLLM/SGLang ``iquest_loopcoder.py`` and the HF ``modeling_iquestloopcoder.py``.
* the whole Llama-style stack runs ``loop_num`` (2) times, final norm once at the end
* loop 0 is plain causal attention and writes the layer's *global* KV slot
* loop r>=1 attends twice and mixes per head with g = sigmoid(q_h . w_h + b_h):
    out = g * Attn(q, global KV of loop 0, read-only) + (1-g) * Attn(q, local KV)
  where the local slot is a ``loop_window_size`` sliding window owned by loop r (64 tokens in the
  Instruct checkpoint, 8192 in Thinking)
So a later loop adds only a window of KV per layer.
"""

from __future__ import annotations

import torch
from torch import nn

from simpleloop.kernels import use_triton
from simpleloop.kernels.gemm import linear
from simpleloop.layers.attention import LoopAttention
from simpleloop.layers.basic import LMHead, RMSNorm, SiluAndMul, VocabEmbedding, norm_ready
from simpleloop.distributed.parallel_state import get_tp_rank, get_tp_size
from simpleloop.layers.linear import (MergedColumnParallelLinear, QKVParallelLinear, RowParallelLinear,
                                      check_checkpoint_shape, default_weight_loader)
from simpleloop.layers.rotary import rope_from_config
from simpleloop.loop.cache_layout import CacheLayout, KVSlotSpec
from simpleloop.loop.spec import LoopRuntime, LoopSpec
from simpleloop.model_executor import prune
from simpleloop.models.base import LoopCausalLM

GLOBAL_LOCAL = "loop0_global+local_window"


def _head_dim(config) -> int:
    return config.get("head_dim") or config.hidden_size // config.num_attention_heads


class LoopGateProjection(nn.Module):
    """Per-head gate; parameter names match ``model.gate_projections.{i}.{weight,bias}``."""

    def __init__(self, num_heads: int, head_dim: int):
        super().__init__()
        tp, self.tp_rank = get_tp_size(), get_tp_rank()
        assert num_heads % tp == 0
        self.tp_size = tp
        self.num_heads = num_heads // tp  # a tensor-parallel rank gates its own heads
        self.head_dim = head_dim
        self.weight = nn.Parameter(torch.empty(self.num_heads, head_dim))
        self.bias = nn.Parameter(torch.empty(self.num_heads))
        self.weight.weight_loader = self.bias.weight_loader = self._load_heads

    def _load_heads(self, param: nn.Parameter, loaded: torch.Tensor, shard_id=None) -> None:
        check_checkpoint_shape(loaded, (self.num_heads * self.tp_size, *param.shape[1:]))  # (every head, then ours)
        default_weight_loader(param, loaded.narrow(0, self.tp_rank * self.num_heads, self.num_heads))

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        t = q.shape[0]
        qh = q.view(t, self.num_heads, self.head_dim)
        gate = torch.sigmoid(torch.einsum("thd,hd->th", qh.float(), self.weight.float()) + self.bias.float())
        return gate[:, :, None].expand(t, self.num_heads, self.head_dim).reshape(t, -1).to(q.dtype)


class IQuestMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(config.hidden_size, [config.intermediate_size] * 2)
        self.down_proj = RowParallelLinear(config.intermediate_size, config.hidden_size)
        self.act_fn = SiluAndMul()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_up_proj(x)))

    def forward_rows(self, x):
        """``forward`` over a few rows of a prefill forward, with those rows' bits (``model_executor/prune.py``)."""
        return prune.rows_linear(prune.silu_and_mul(prune.rows_linear(x, self.gate_up_proj)), self.down_proj)


class IQuestAttention(nn.Module):
    def __init__(self, config, layer_id: int):
        super().__init__()
        head_dim = _head_dim(config)
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size, head_dim, config.num_attention_heads, config.num_key_value_heads
        )
        self.o_proj = RowParallelLinear(config.num_attention_heads * head_dim, config.hidden_size)
        self.rotary_emb = rope_from_config(config, head_dim)
        self.attn = LoopAttention(
            layer_id, self.qkv_proj.num_heads, self.qkv_proj.num_kv_heads, head_dim, head_dim**-0.5
        )

    def _out(self, o, keep):
        """o_proj; with ``keep``, on those rows only (every token's K/V is written already; prune.py)."""
        return self.o_proj(o) if keep is None else prune.rows_linear(o.index_select(0, keep), self.o_proj)

    def forward(self, positions, h, fb, loop_idx, gate_proj: LoopGateProjection, keep=None):
        q, k, v = self.qkv_proj.split(self.qkv_proj(h))
        if loop_idx == 0:
            return self._out(self.attn(q, k, v, fb, 0, rope=self.rotary_emb, positions=positions, q_owned=True), keep)
        global_slot = fb.cache_layout.slot(self.attn.layer_id, 0)
        # the local visit rotates q; the global visit and the gate read the rotated q it hands
        # back (in place, or a contiguous tensor for a backend that would copy q on each visit)
        local_out, q = self.attn(q, k, v, fb, loop_idx, rope=self.rotary_emb, positions=positions,
                                 q_owned=True, return_q=True)
        global_out = self.attn(q, None, None, fb, slot=global_slot, save_kv=False)
        if use_triton(q):
            from simpleloop.kernels.triton_ops import gate_mix

            return self._out(gate_mix(q, gate_proj.weight, gate_proj.bias, global_out, local_out), keep)
        gate = gate_proj(q)
        return self._out(global_out * gate + local_out * (1 - gate), keep)


class IQuestDecoderLayer(nn.Module):
    def __init__(self, config, layer_id: int):
        super().__init__()
        self.self_attn = IQuestAttention(config, layer_id)
        self.mlp = IQuestMLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, positions, h, residual, fb, loop_idx, gate_proj, keep=None):
        """Pre-norm block on a (delta, residual) stream: the residual adds run inside the
        fused add+RMSNorm, with the same bf16 rounding as ``h + delta``. ``keep``: the output
        projection, the MLP and the residual on these rows only (prune.py)."""
        # (decode steps: each norm loads the residual before its PDL wait; the SiLU-and-mul / the fused rope + KV
        # store between the residual's writer and the norm wait for their predecessors before they let their
        # dependents launch: ``norm_cute``. Tensor parallelism hands the layer a pending all-reduce, whose norms run
        # in the all-reduce's kernel.)
        ready = (type(h) is torch.Tensor and getattr(fb, "kv_pool", None) is not None
                 and self.self_attn.attn.fuses_rope(fb, h))
        if residual is None:
            residual, x = h, self.input_layernorm(h)
        else:
            x, residual = self.input_layernorm(h, residual, **norm_ready(ready))
        h = self.self_attn(positions, x, fb, loop_idx, gate_proj, keep)
        if keep is not None:
            residual = residual.index_select(0, keep)
        x, residual = self.post_attention_layernorm(h, residual, **norm_ready(ready and keep is None))
        return (self.mlp(x) if keep is None else self.mlp.forward_rows(x)), residual


class IQuestModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        n = config.num_hidden_layers
        self.embed_tokens = VocabEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([IQuestDecoderLayer(config, i) for i in range(n)])
        self.gate_projections = nn.ModuleList(
            [LoopGateProjection(config.num_attention_heads, _head_dim(config)) for _ in range(n)]
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)


class IQuestLoopCoderForCausalLM(LoopCausalLM):
    prunes_final_layer = True

    @classmethod
    def get_loop_spec(cls, config) -> LoopSpec:
        return LoopSpec.fixed(int(config.get("loop_num", 2)), (GLOBAL_LOCAL,))

    def __init__(self, config, runtime: LoopRuntime):
        super().__init__(config, runtime)
        self.model = IQuestModel(config)
        self.tie = bool(config.get("tie_word_embeddings", False))
        if not self.tie:
            self.lm_head = LMHead(config.vocab_size, config.hidden_size)
        if runtime.kv_policy != GLOBAL_LOCAL:
            raise ValueError(f"IQuest LoopCoder only supports the {GLOBAL_LOCAL!r} KV layout")
        kv_heads = self.model.layers[0].self_attn.qkv_proj.num_kv_heads
        window = int(config.get("loop_window_size", 64))
        layout = CacheLayout(GLOBAL_LOCAL)
        for loop_idx in range(runtime.max_loops):
            for i in range(config.num_hidden_layers):
                spec = KVSlotSpec(kv_heads, _head_dim(config), sliding_window=None if loop_idx == 0 else window)
                layout.bind(i, loop_idx, layout.add_slot(spec, f"L{i}.r{loop_idx}"))
        self.cache_layout = layout

    def embed(self, input_ids, fb):
        return {"h": self.model.embed_tokens(input_ids)}

    def loop_step(self, state, loop_idx, fb):
        h, residual = state["h"], None
        layers = self.model.layers
        keep = getattr(fb, "keep_rows", None)  # (a ForwardBatch; training batches have none)
        keep = keep if keep is not None and loop_idx == fb.num_loops[0] - 1 else None
        for i, (layer, gate) in enumerate(zip(layers, self.model.gate_projections)):
            h, residual = layer(fb.positions, h, residual, fb, loop_idx, gate, keep if i == len(layers) - 1 else None)
        return {"h": h + residual}

    def loop_output(self, state):
        return state["h"]

    def coda(self, state, fb):
        return self.model.norm(state["h"])

    def prune_shapes(self):
        layer = self.model.layers[-1]
        ws = (layer.self_attn.o_proj.weight, layer.mlp.gate_up_proj.weight, layer.mlp.down_proj.weight)
        return ([tuple(w.shape) for w in ws], self.config.hidden_size, layer.mlp.down_proj.weight.shape[1],
                self.model.norm.eps)

    def compute_logits(self, hidden):
        weight = self.model.embed_tokens.weight if self.tie else self.lm_head.weight
        return linear(hidden, weight)

    def remap_weight_name(self, name):
        if self.tie and name == "lm_head.weight":
            return None
        return name
