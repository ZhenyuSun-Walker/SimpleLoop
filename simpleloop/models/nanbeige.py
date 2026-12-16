"""Nanbeige4.2 (2026-07): the whole Llama-style stack is looped ``num_loops`` times.

Reference: SGLang ``nanbeige.py`` and the HF ``modeling_nanbeige.py``.
Between loops the residual is folded back in and (unless ``skip_loop_final_norm``)
the final RMSNorm is applied; after the last loop the final norm is applied once.
Expressed depth-agnostically: ``loop_step`` returns the folded stream, the *next*
``loop_step`` normalizes its input, and ``coda`` applies the final norm.
"""

from __future__ import annotations

import torch
from torch import nn

from simpleloop.kernels.gemm import linear
from simpleloop.layers.attention import LoopAttention
from simpleloop.layers.basic import LMHead, RMSNorm, SiluAndMul, VocabEmbedding, norm_ready
from simpleloop.layers.linear import MergedColumnParallelLinear, QKVParallelLinear, RowParallelLinear
from simpleloop.layers.rotary import rope_from_config
from simpleloop.loop.cache_layout import KVSlotSpec, build_layout
from simpleloop.loop.spec import PER_LOOP, LoopRuntime, LoopSpec
from simpleloop.model_executor import prune
from simpleloop.models.base import LoopCausalLM


def _head_dim(config) -> int:
    return config.get("head_dim") or config.hidden_size // config.num_attention_heads


class NanbeigeMLP(nn.Module):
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


class NanbeigeAttention(nn.Module):
    def __init__(self, config, layer_id: int):
        super().__init__()
        head_dim = _head_dim(config)
        bias = bool(config.get("attention_bias", False))
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size, head_dim, config.num_attention_heads, config.num_key_value_heads, bias=bias
        )
        self.o_proj = RowParallelLinear(config.num_attention_heads * head_dim, config.hidden_size, bias=bias)
        self.rotary_emb = rope_from_config(config, head_dim)
        self.attn = LoopAttention(
            layer_id, self.qkv_proj.num_heads, self.qkv_proj.num_kv_heads, head_dim, head_dim**-0.5
        )

    def forward(self, positions, h, fb, loop_idx, keep=None):
        q, k, v = self.qkv_proj.split(self.qkv_proj(h))
        # (q is not read again: a backend that takes contiguous queries gets them rotated that way)
        # (``keep``: every token's K/V is written; the output only on the kept rows, attended for those alone where
        # the backend can)
        o = self.attn(q, k, v, fb, loop_idx, rope=self.rotary_emb, positions=positions, q_owned=True,
                      kept=keep is not None)
        return self.o_proj(o) if keep is None else prune.rows_linear(o, self.o_proj)


class NanbeigeDecoderLayer(nn.Module):
    def __init__(self, config, layer_id: int):
        super().__init__()
        self.self_attn = NanbeigeAttention(config, layer_id)
        self.mlp = NanbeigeMLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, positions, h, residual, fb, loop_idx, keep=None):
        """``keep``: run the output projection, the MLP and the residual on these rows only (prune.py)."""
        # (each norm loads the residual before its PDL wait: the SiLU-and-mul / the fused rope + KV store between the
        # residual's writer and the norm wait for their predecessors before they let their dependents launch;
        # ``kernels/norm_cute.py``. Training batches have no KV pool; tensor parallelism hands the layer a pending
        # all-reduce, whose norms run in the all-reduce's kernel.)
        ready = (type(h) is torch.Tensor and getattr(fb, "kv_pool", None) is not None
                 and self.self_attn.attn.fuses_rope(fb, h))
        if residual is None:
            residual, h = h, self.input_layernorm(h)
        else:
            h, residual = self.input_layernorm(h, residual, **norm_ready(ready))
        h = self.self_attn(positions, h, fb, loop_idx, keep)
        if keep is not None:
            residual = residual.index_select(0, keep)
        h, residual = self.post_attention_layernorm(h, residual, **norm_ready(ready and keep is None))
        return (self.mlp(h) if keep is None else self.mlp.forward_rows(h)), residual


class NanbeigeModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = VocabEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([NanbeigeDecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)


class NanbeigeForCausalLM(LoopCausalLM):
    prunes_final_layer = True
    prunes_final_attention = True

    @classmethod
    def get_loop_spec(cls, config) -> LoopSpec:
        return LoopSpec.fixed(max(int(config.get("num_loops", 1)), 1), (PER_LOOP,))

    def __init__(self, config, runtime: LoopRuntime):
        super().__init__(config, runtime)
        self.model = NanbeigeModel(config)
        self.tie = bool(config.get("tie_word_embeddings", False))
        if not self.tie:
            self.lm_head = LMHead(config.vocab_size, config.hidden_size)
        self.norm_between_loops = not config.get("skip_loop_final_norm", False)
        kv_heads = self.model.layers[0].self_attn.qkv_proj.num_kv_heads
        slots = {i: KVSlotSpec(kv_heads, _head_dim(config)) for i in range(config.num_hidden_layers)}
        self.cache_layout = build_layout(runtime.kv_policy, slots, range(config.num_hidden_layers), runtime.max_loops)

    def embed(self, input_ids, fb):
        return {"h": self.model.embed_tokens(input_ids)}

    def loop_step(self, state, loop_idx, fb):
        h = state["h"]
        if loop_idx > 0 and self.norm_between_loops:
            h = self.model.norm(h)
        residual = None
        layers = self.model.layers
        keep = getattr(fb, "keep_rows", None)  # (a ForwardBatch; training batches have none)
        keep = keep if keep is not None and loop_idx == fb.num_loops[0] - 1 else None
        for i, layer in enumerate(layers):
            h, residual = layer(fb.positions, h, residual, fb, loop_idx, keep if i == len(layers) - 1 else None)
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
