"""Ouro / LoopLM (ByteDance Seed, 2025-10): the whole decoder stack is looped.

Reference: vLLM ``ouro.py`` (v0.11.1-v0.26.0) and the HF ``modeling_ouro.py``.
* every loop runs all layers and ends with the final RMSNorm, whose output is both the
  next loop's input and (after the last loop) the LM-head input; no re-injection
* sandwich norms: attn -> input_layernorm_2, mlp -> post_attention_layernorm_2
* per-loop KV (``total_ut_steps`` copies); the checkpoint also has an exit gate
  (``model.early_exit_gate``) trained to exit after any of the steps, so depths
  1..total_ut_steps are within the trained range
* ``last_loop`` (opt-in, not the trained policy): the paper's decode-time KV sharing
  (Ouro, arXiv 2510.25741, Table 14: last-step reuse during decoding). Every step of a
  layer shares one slot, so earlier tokens are visible through their last step's KV
  only: 1/R of the KV memory. Tokens of one forward (a prefill chunk) still see each
  other's current-step KV, so a single-chunk prefill is exact; decoded tokens, later
  chunks and prefix-cache hits see the shared KV. The paper reports GSM8K 78.85 vs.
  78.92 and MATH-500 80.40 vs. 82.40 against the full cache
"""

from __future__ import annotations

import torch
from torch import nn

from simpleloop.kernels.gemm import linear
from simpleloop.layers.attention import LoopAttention
from simpleloop.layers.basic import LMHead, RMSNorm, SiluAndMul, VocabEmbedding, norm_add_norm
from simpleloop.layers.linear import MergedColumnParallelLinear, QKVParallelLinear, ReplicatedLinear, RowParallelLinear
from simpleloop.layers.rotary import rope_from_config
from simpleloop.loop.cache_layout import KVSlotSpec, build_layout
from simpleloop.loop.spec import LAST_LOOP, PER_LOOP, LoopRuntime, LoopSpec
from simpleloop.models.base import LoopCausalLM


def _head_dim(config) -> int:
    return config.get("head_dim") or config.hidden_size // config.num_attention_heads


class OuroMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(config.hidden_size, [config.intermediate_size] * 2)
        self.down_proj = RowParallelLinear(config.intermediate_size, config.hidden_size)
        self.act_fn = SiluAndMul()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_up_proj(x)))


class OuroAttention(nn.Module):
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

    def forward(self, positions, h, fb, loop_idx):
        q, k, v = self.qkv_proj.split(self.qkv_proj(h))
        return self.o_proj(self.attn(q, k, v, fb, loop_idx, rope=self.rotary_emb, positions=positions, q_owned=True))


class OuroDecoderLayer(nn.Module):
    def __init__(self, config, layer_id: int):
        super().__init__()
        eps = config.rms_norm_eps
        self.self_attn = OuroAttention(config, layer_id)
        self.mlp = OuroMLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps)
        self.input_layernorm_2 = RMSNorm(config.hidden_size, eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps)
        self.post_attention_layernorm_2 = RMSNorm(config.hidden_size, eps)

    def forward(self, positions, h, residual, fb, loop_idx, attn=None, pending=None):
        """Returns ``(m, residual)``: the MLP's output before its sandwich norm
        ``post_attention_layernorm_2``, which the caller applies together with the residual
        add and the norm that follows (the next layer's ``input_layernorm`` or the loop's
        final norm: ``norm_add_norm``, one kernel for the three). ``pending``: that norm of
        the layer before, for this layer's input ``h`` (``residual`` is None at a loop's
        first layer, whose input is normalized already).

        ``attn(layer, h)``: another attention in place of this layer's own (a drafter that
        shares the layer's norms and MLP, see ``OuroForCausalLM.draft_pass``)."""
        if residual is None:
            residual, h = h, self.input_layernorm(h)
        else:
            h, residual = norm_add_norm(h, residual, pending, self.input_layernorm)
        a = self.self_attn(positions, h, fb, loop_idx) if attn is None else attn(self, h)
        h, residual = norm_add_norm(a, residual, self.input_layernorm_2, self.post_attention_layernorm)
        return self.mlp(h), residual


class OuroModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = VocabEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([OuroDecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        # Loaded for exit policies; the fixed-depth path does not evaluate it.
        self.early_exit_gate = ReplicatedLinear(config.hidden_size, 1, bias=True)


class OuroForCausalLM(LoopCausalLM):
    loop_range_graphs = True  # the looped stack is the whole program

    @classmethod
    def get_loop_spec(cls, config) -> LoopSpec:
        steps = config.get("total_ut_steps", 4)
        # per_loop is what the checkpoint was trained with (the default); last_loop is the
        # paper's lossy decode-time sharing, available on request (see the module docstring)
        return LoopSpec(default_loops=steps, min_loops=1, max_loops=steps, kv_policies=(PER_LOOP, LAST_LOOP),
                        has_exit_gate=True)

    def __init__(self, config, runtime: LoopRuntime):
        super().__init__(config, runtime)
        self.model = OuroModel(config)
        self.tie = bool(config.get("tie_word_embeddings", False))
        if not self.tie:
            self.lm_head = LMHead(config.vocab_size, config.hidden_size)
        layer_types = config.get("layer_types") or ["full_attention"] * config.num_hidden_layers
        qkv = self.model.layers[0].self_attn.qkv_proj
        slots = {
            i: KVSlotSpec(
                qkv.num_kv_heads,
                _head_dim(config),
                sliding_window=config.get("sliding_window") if t == "sliding_attention" else None,
            )
            for i, t in enumerate(layer_types)
        }
        self.cache_layout = build_layout(runtime.kv_policy, slots, range(config.num_hidden_layers), runtime.max_loops)

    def embed(self, input_ids, fb):
        return {"h": self.model.embed_tokens(input_ids)}

    def _stack(self, h, positions, fb, loop_idx, attn=None):
        """Every layer, then the final norm: one visit of the looped stack."""
        residual, pending = None, None
        for layer in self.model.layers:
            h, residual = layer(positions, h, residual, fb, loop_idx, attn, pending)
            pending = layer.post_attention_layernorm_2
        h, _ = norm_add_norm(h, residual, pending, self.model.norm)
        return h

    def loop_step(self, state, loop_idx, fb):
        return {"h": self._stack(state["h"], fb.positions, fb, loop_idx)}

    def coda(self, state, fb):
        return state["h"]

    def loop_output(self, state):
        return state["h"]

    def early_hidden(self, state, fb):
        # every loop ends with the final norm: its output is the LM head's input at any depth
        return state["h"]

    def draft_pass(self, input_ids, attn):
        """One pass over the layers with ``attn(layer, h) -> [T, hidden]`` (h: the layer's
        normalised input) as every layer's attention: the LFlash drafter, which shares the
        embeddings, norms, MLPs and LM head with the target (``speculative/lflash.py``).
        Returns the LM head's input [T, hidden]; writes no KV."""
        return self._stack(self.model.embed_tokens(input_ids), None, None, 0, attn)

    def exit_gate_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """lambda_r = sigmoid(gate(h_r)): per-token exit hazard after loop r."""
        return self.model.early_exit_gate(hidden).squeeze(-1)

    def compute_logits(self, hidden):
        weight = self.model.embed_tokens.weight if self.tie else self.lm_head.weight
        return linear(hidden, weight)

    def remap_weight_name(self, name):
        if self.tie and name == "lm_head.weight":
            return None
        return name
