"""Rotary position embedding.

cos/sin are computed once per (forward batch, rope config) and reused by every layer
and every loop iteration: a looped model applies the same rope ``layers x loops``
times per token, so caching per batch matters more than for a normal model.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from simpleloop.kernels import use_flashinfer

# Positions covered by the fused kernel's cos/sin table; the ModelRunner raises it to
# the serving context length. One table per rope config and device, shared by layers.
_MAX_POSITIONS = 1 << 17
_COS_SIN_TABLES: dict[tuple, torch.Tensor] = {}
# a small int per frequency identity (``_table_key``): the batch cache's key, looked up at every layer, hashes it cheaply
_FREQ_IDS: dict[tuple, int] = {}


def freq_id(table_key: tuple) -> int:
    return _FREQ_IDS.setdefault(table_key, len(_FREQ_IDS))


def set_max_positions(n: int) -> None:
    """Raise the tables' length (an engine's context). The shorter tables stay in ``_COS_SIN_TABLES`` (their keys hold
    the length): an engine built before, in the same process, may have captured CUDA graphs that read them, and a
    replay does not look the table up again (freeing it let the graphs read whatever reused the memory)."""
    global _MAX_POSITIONS
    if n > _MAX_POSITIONS:
        _MAX_POSITIONS = n


def _llama3_inv_freq(inv_freq: torch.Tensor, scaling: dict[str, Any]) -> torch.Tensor:
    factor = scaling["factor"]
    low = scaling.get("low_freq_factor", 1.0)
    high = scaling.get("high_freq_factor", 4.0)
    old_ctx = scaling["original_max_position_embeddings"]
    low_wavelen, high_wavelen = old_ctx / low, old_ctx / high
    wavelen = 2 * math.pi / inv_freq
    scaled = torch.where(wavelen > low_wavelen, inv_freq / factor, inv_freq)
    smooth = (old_ctx / wavelen - low) / (high - low)
    mid = (1 - smooth) * scaled / factor + smooth * scaled
    is_mid = (wavelen >= high_wavelen) & (wavelen <= low_wavelen)
    return torch.where(is_mid, mid, scaled)


class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        head_dim: int,
        rotary_dim: int | None = None,
        base: float = 10000.0,
        is_neox_style: bool = True,
        scaling: dict[str, Any] | None = None,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.rotary_dim = rotary_dim or head_dim
        self.is_neox_style = is_neox_style
        # float64 on CPU (MPS has no float64), then moved to the construction device.
        target_device = torch.empty(0).device
        inv_freq = 1.0 / (
            base ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float64, device="cpu") / self.rotary_dim)
        )
        rope_type = (scaling or {}).get("rope_type", (scaling or {}).get("type", "default"))
        if rope_type == "linear":
            inv_freq = inv_freq / scaling["factor"]
        elif rope_type == "llama3":
            inv_freq = _llama3_inv_freq(inv_freq, scaling)
        elif rope_type != "default":
            raise NotImplementedError(f"rope type {rope_type!r} is not implemented yet")
        # Hashable identity of the frequencies, taken on CPU (no device sync at run time).
        self._table_key = ("rope_table", is_neox_style, tuple(inv_freq.float().tolist()))
        self.register_buffer("inv_freq", inv_freq.float().to(target_device), persistent=False)
        # the batch's cos / sin (``fb.scratch``) by the frequencies themselves, as the table: layers whose base and
        # rope type agree may still scale them differently (``linear`` factors)
        self._cache_key = ("rope", freq_id(self._table_key))

    def _cos_sin(self, positions: torch.Tensor, scratch: dict | None):
        if scratch is not None and self._cache_key in scratch:
            return scratch[self._cache_key]
        freqs = positions.float()[:, None] * self.inv_freq.to(positions.device)[None, :]
        cos_sin = (freqs.cos(), freqs.sin())
        if scratch is not None:
            scratch[self._cache_key] = cos_sin
        return cos_sin

    def _apply_rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        t = x.shape[0]
        x = x.view(t, -1, self.head_dim)
        rot, rest = x[..., : self.rotary_dim].float(), x[..., self.rotary_dim :]
        cos, sin = cos[:, None, :], sin[:, None, :]
        if self.is_neox_style:
            x1, x2 = rot.chunk(2, dim=-1)
            out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
        else:
            x1, x2 = rot[..., 0::2], rot[..., 1::2]
            out = torch.stack([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).flatten(-2)
        return torch.cat([out.to(x.dtype), rest], dim=-1).view(t, -1)

    def _cos_sin_table(self, device: torch.device) -> torch.Tensor:
        """[max_positions, rotary_dim] float32, cos | sin halves (FlashInfer/vLLM layout)."""
        key = (*self._table_key, _MAX_POSITIONS, str(device))
        table = _COS_SIN_TABLES.get(key)
        if table is None:
            t = torch.arange(_MAX_POSITIONS, dtype=torch.float32, device=device)
            freqs = t[:, None] * self.inv_freq.to(device)[None, :]
            table = torch.cat([freqs.cos(), freqs.sin()], dim=-1).contiguous()
            _COS_SIN_TABLES[key] = table
        return table

    def rotate_and_store(self, positions, q, k, v, k_buf, v_buf, loc, num_heads, num_kv_heads, q_norm=None, k_norm=False,
                         contiguous_q=False):
        """Fused rope + K/V cache write (Triton); see ``LoopAttention.forward``."""
        from simpleloop.kernels.triton_ops import rope_qk_store

        scale, factor, eps = q_norm if q_norm is not None else (None, 1.0, 1e-6)
        return rope_qk_store(
            positions, q, k, v, self._cos_sin_table(q.device), self.rotary_dim, self.is_neox_style, k_buf, v_buf, loc,
            num_heads, num_kv_heads, q_norm_scale=scale, q_norm_factor=factor, k_norm=k_norm, eps=eps,
            contiguous_q=contiguous_q,
        )

    def forward(self, positions: torch.Tensor, q: torch.Tensor, k: torch.Tensor, scratch: dict | None = None):
        """Returns rotated (q, k). On the fused path they are rotated in place."""
        if use_flashinfer(q) and q.stride(-1) == 1 and k.stride(-1) == 1:
            from flashinfer.rope import apply_rope_with_cos_sin_cache_inplace

            apply_rope_with_cos_sin_cache_inplace(
                positions, q, k, self.head_dim, self._cos_sin_table(q.device), self.is_neox_style
            )
            return q, k
        cos, sin = self._cos_sin(positions, scratch)
        return self._apply_rope(q, cos, sin), self._apply_rope(k, cos, sin)


def rope_from_config(config, head_dim: int, layer_type: str | None = None, is_neox_style: bool = True) -> RotaryEmbedding:
    """Read rope settings from either HF v4 (``rope_theta``/``rope_scaling``) or v5
    (``rope_parameters``, optionally keyed by layer type) config conventions."""
    params = config.get("rope_parameters")
    if isinstance(params, dict) and layer_type is not None and layer_type in params:
        params = params[layer_type]
    if isinstance(params, dict) and ("rope_theta" in params or "rope_type" in params):
        base = params.get("rope_theta", config.get("rope_theta", 10000.0))
        scaling = params
        partial = params.get("partial_rotary_factor", config.get("partial_rotary_factor", 1.0))
    else:
        base = config.get("rope_theta", 10000.0)
        scaling = config.get("rope_scaling")
        partial = config.get("partial_rotary_factor", 1.0)
    return RotaryEmbedding(
        head_dim,
        rotary_dim=int(head_dim * partial),
        base=base,
        is_neox_style=is_neox_style,
        scaling=scaling,
    )
