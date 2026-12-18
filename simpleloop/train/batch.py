"""The training forward batch and the training attention backend.

Training runs the engine's model files (``models/*.py``) unchanged. A model file reads a handful of
``ForwardBatch`` fields (``positions``, ``scratch``, ``cache_layout``, ``attn_backend``, ``kv_pool``);
``TrainBatch`` provides them for a packed batch of whole sequences with no KV cache:

* every sequence of the batch is computed from its first token (no prefix, no paging, no KV writes);
* attention is causal within each sequence (``cu_seqlens``), with the slot's sliding window, and a visit
  that reads another slot's KV (IQuest's global visit, ``save_kv=False``) reads the K/V that slot's
  visit computed earlier in the same forward;
* ``kv_pool`` is a stub with no dtype, so ``LoopAttention`` never takes the fused rope + KV-write path.

Under autograd the layers run their PyTorch reference ops (``kernels.use_flashinfer`` / ``use_triton``
are off while grad is enabled); without grad (a frozen teacher's forward, evaluation) they run the
fused inference kernels, which write only fresh activations in place.
"""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F

from simpleloop.loop.cache_layout import CacheLayout
from simpleloop.loop.spec import LAST_LOOP, PER_LOOP

KERNELS = ("auto", "sdpa", "fa4", "fa3")


class _NoKVPool:
    """``fb.kv_pool`` of a training batch: no pool (``LoopAttention.fuses_rope`` compares its dtype)."""

    dtype = None


class BatchState:
    """What the visits of one forward share: the rope cos/sin cache (``scratch``) and the K/V a visit keeps
    for later read-only visits (IQuest's global visit). A plain object on purpose: FSDP2's input cast rebuilds
    dataclasses and dicts per unit call (``torch.distributed.utils._apply_to_tensors``), so state held in a
    dict would not reach the next layer; an object of another type is passed through as it is."""

    __slots__ = ("scratch",)

    def __init__(self):
        self.scratch: dict = {}


@functools.cache
def _fa4():
    try:
        from flash_attn.cute import flash_attn_varlen_func

        return flash_attn_varlen_func
    except Exception:  # noqa: BLE001 - not installed / no CUDA toolchain
        return None


@functools.cache
def _fa3():
    try:
        from flash_attn_interface import flash_attn_varlen_func

        return flash_attn_varlen_func
    except Exception:  # noqa: BLE001
        return None


def resolve_kernel(name: str, device: torch.device, dtype: torch.dtype, head_dim: int) -> str:
    """``auto``: FlashAttention 4 varlen (forward and backward) on sm90 / sm100 in fp16 / bf16 with a
    supported head size, else FlashAttention 3 on sm90, else SDPA per sequence (any device, exact)."""
    if name not in KERNELS:
        raise ValueError(f"attention kernel {name!r}: one of {KERNELS}")
    if name in ("fa4", "fa3"):  # an explicit FlashAttention kernel must exist and fit, or fail now, not mid-forward
        major = torch.cuda.get_device_capability(device)[0] if device.type == "cuda" else 0
        arch_ok = major in (9, 10) if name == "fa4" else major == 9
        if (_fa4() if name == "fa4" else _fa3()) is None:
            raise ValueError(f"attention kernel {name!r}: FlashAttention {name[-1]} is not installed")
        if not arch_ok or dtype not in (torch.float16, torch.bfloat16) or head_dim % 8 or head_dim > 256:
            raise ValueError(f"attention kernel {name!r} does not run on {device} / {dtype} / head_dim {head_dim}")
    if name != "auto":
        return name
    if device.type != "cuda" or dtype not in (torch.float16, torch.bfloat16) or head_dim % 8 or head_dim > 256:
        return "sdpa"
    major = torch.cuda.get_device_capability(device)[0]
    if major in (9, 10) and _fa4() is not None and head_dim >= 64:
        return "fa4"
    if major == 9 and _fa3() is not None:
        return "fa3"
    return "sdpa"


class TrainAttention:
    """Attention backend of training forwards (the ``AttentionBackend.forward`` contract)."""

    def __init__(self, kernel: str = "sdpa", deterministic: bool = False):
        self.kernel = kernel
        self.deterministic = deterministic

    def init_forward_metadata(self, fb) -> None:  # (the engine's hook; nothing to plan)
        pass

    def forward(self, q, k, v, layer, fb: "TrainBatch", slot: int, save_kv: bool) -> torch.Tensor:
        if k is None:  # a read-only visit: the K/V this slot's own visit computed in this forward
            try:
                k, v = fb.scratch[("train_kv", slot)]
            except KeyError:
                raise RuntimeError(f"slot {slot} is read before any visit of this forward wrote it") from None
        elif save_kv and fb.keep_kv:
            fb.scratch[("train_kv", slot)] = (k, v)
        window = fb.cache_layout.slots[slot].sliding_window
        t = q.shape[0]
        qh = q.reshape(t, layer.num_heads, layer.head_dim)
        kh = k.reshape(t, layer.num_kv_heads, layer.head_dim)
        vh = v.reshape(t, layer.num_kv_heads, layer.v_head_dim)
        if self.kernel == "sdpa":
            out = self._sdpa(qh, kh, vh, layer, fb, window)
        else:
            fn = _fa4() if self.kernel == "fa4" else _fa3()
            if self.kernel == "fa4":
                ws = (None, None) if window is None else (window - 1, 0)
            else:
                ws = (-1, -1) if window is None else (window - 1, 0)
            out = fn(qh, kh, vh, cu_seqlens_q=fb.cu_seqlens, cu_seqlens_k=fb.cu_seqlens, max_seqlen_q=fb.max_seqlen,
                     max_seqlen_k=fb.max_seqlen, softmax_scale=layer.scaling, causal=True, window_size=ws,
                     deterministic=self.deterministic)
            if isinstance(out, tuple):
                out = out[0]
        return out.reshape(t, layer.num_heads * layer.v_head_dim)

    @staticmethod
    def _sdpa(q, k, v, layer, fb, window):
        gqa = layer.num_heads != layer.num_kv_heads
        outs = []
        for s, e in zip(fb.seq_starts, fb.seq_ends):
            qi, ki, vi = q[s:e].transpose(0, 1), k[s:e].transpose(0, 1), v[s:e].transpose(0, 1)
            if window is None:
                oi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=True, scale=layer.scaling, enable_gqa=gqa)
            else:
                n = e - s
                i = torch.arange(n, device=q.device)
                mask = (i[None, :] <= i[:, None]) & (i[None, :] > i[:, None] - window)
                oi = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=mask, scale=layer.scaling, enable_gqa=gqa)
            outs.append(oi.transpose(0, 1))
        return torch.cat(outs, 0)


_FIELDS = ("input_ids", "positions", "labels", "seq_lens", "cache_layout", "attn_backend", "cu_seqlens", "keep_kv",
           "state", "kv_pool", "mm", "logits_mode", "num_pad", "label_rows")


class TrainBatch:
    """A packed batch of sequences for a training forward (see the module docstring).

    ``input_ids`` / ``positions`` / ``labels``: [T]; ``labels[t]`` is the token to predict at t, or
    -100 (no loss: the last token of a sequence that ends a document, a prompt token of SFT data, padding).
    ``num_pad``: padding tokens at the end, the last sequence (a micro-batch packed by whole documents is padded to
    its size); the FLOP and token counts leave them out. ``cu_seqlens``: [N + 1] int32 on the device (built from
    ``seq_lens`` when not given); ``keep_kv``: keep each visit's K/V for later read-only visits (IQuest's layout).
    ``label_rows``: [n] the indices of the tokens whose label is not -100, ascending (built from ``labels`` when not
    given): the only rows the losses run the LM head on.

    A plain class, not a dataclass: FSDP2 rebuilds a dataclass argument (twice, through its constructor) and walks
    its fields, the per-sequence lists included, on every call of every unit to cast floating-point inputs and to
    find tensors that need gradients; a training batch has neither (integer tensors only), and passes through as it
    is. ``replace`` copies it with some fields changed."""

    def __init__(self, input_ids: torch.Tensor, positions: torch.Tensor, labels: torch.Tensor | None,
                 seq_lens: list[int], cache_layout: CacheLayout, attn_backend: TrainAttention,
                 cu_seqlens: torch.Tensor | None = None, keep_kv: bool = False, state: BatchState | None = None,
                 kv_pool: _NoKVPool | None = None, mm: object = None, logits_mode: str = "all", num_pad: int = 0,
                 label_rows: torch.Tensor | None = None):
        self.input_ids, self.positions, self.labels = input_ids, positions, labels
        self.seq_lens = seq_lens
        self.cache_layout, self.attn_backend = cache_layout, attn_backend
        self.keep_kv = keep_kv
        self.state = state if state is not None else BatchState()
        self.kv_pool = kv_pool if kv_pool is not None else _NoKVPool()
        self.mm, self.logits_mode, self.num_pad = mm, logits_mode, num_pad
        if sum(self.seq_lens) != self.input_ids.shape[0]:
            raise ValueError(f"sequence lengths {sum(self.seq_lens)} != {self.input_ids.shape[0]} tokens")
        starts = [0]
        for n in self.seq_lens:
            starts.append(starts[-1] + n)
        self.seq_starts, self.seq_ends = starts[:-1], starts[1:]
        self.max_seqlen = max(self.seq_lens)
        self.cu_seqlens = (cu_seqlens if cu_seqlens is not None else
                           torch.tensor(starts, dtype=torch.int32, device=self.input_ids.device))
        self.label_rows = (label_rows if label_rows is not None or labels is None else
                           (labels != -100).nonzero().squeeze(1))
        # LoopRunner.run's view of the batch (one depth for every sequence in training)
        self.num_loops = [0] * len(self.seq_lens)

    def replace(self, **changes) -> "TrainBatch":
        """A copy with ``changes`` (field name -> value); the others, ``cu_seqlens`` and ``state`` included, are
        shared with this batch."""
        unknown = set(changes) - set(_FIELDS)
        if unknown:
            raise TypeError(f"TrainBatch has no field {sorted(unknown)[0]!r}")
        if "labels" in changes and "label_rows" not in changes:
            changes["label_rows"] = None  # (built again from the new labels)
        return TrainBatch(**{**{k: getattr(self, k) for k in _FIELDS}, **changes})

    @property
    def scratch(self) -> dict:
        """The forward's shared cache (``ForwardBatch.scratch``), on ``state`` (see ``BatchState``)."""
        return self.state.scratch

    @property
    def num_tokens(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def batch_size(self) -> int:
        return len(self.seq_lens)

    @classmethod
    def from_sequences(cls, seqs: list[list[int]], layout: CacheLayout, backend: TrainAttention,
                       device: torch.device | str = "cpu", labels: list[list[int]] | None = None) -> "TrainBatch":
        """Sequences computed from position 0; labels default to the next token (-100 at the end)."""
        ids = [t for s in seqs for t in s]
        pos = [i for s in seqs for i in range(len(s))]
        if labels is None:
            labels = [list(s[1:]) + [-100] for s in seqs]
        lab = [t for s in labels for t in s]
        dev = torch.device(device)
        return cls(
            input_ids=torch.tensor(ids, dtype=torch.long, device=dev),
            positions=torch.tensor(pos, dtype=torch.long, device=dev),
            labels=torch.tensor(lab, dtype=torch.long, device=dev),
            seq_lens=[len(s) for s in seqs],
            cache_layout=layout,
            attn_backend=backend,
            keep_kv=needs_kv_reads(layout),
        )


def needs_kv_reads(layout: CacheLayout) -> bool:
    """Whether a layout has visits that read another slot's K/V (anything beyond per_loop / last_loop
    keeps every visit's K/V for the forward: IQuest's ``loop0_global+local_window``)."""
    return layout.policy not in (PER_LOOP, LAST_LOOP)
