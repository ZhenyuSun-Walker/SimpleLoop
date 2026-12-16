"""Tensor-parallel linear layers with checkpoint-shard weight loaders (vLLM/SGLang style).

Every parameter carries ``weight_loader(param, loaded, shard_id=None)`` so model
``load_weights`` can pack HF ``q/k/v_proj`` and ``gate/up_proj`` tensors into fused
parameters. ``forward`` returns a tensor (no ``(out, bias)`` tuple).
"""

from __future__ import annotations

import torch
from torch import nn

from simpleloop.distributed.parallel_state import get_tp_group, get_tp_rank, get_tp_size
from simpleloop.kernels.gemm import linear


def default_weight_loader(param: nn.Parameter, loaded: torch.Tensor, shard_id=None) -> None:
    if param.shape != loaded.shape:
        raise ValueError(f"shape mismatch: param {tuple(param.shape)} vs checkpoint {tuple(loaded.shape)}")
    param.data.copy_(loaded)


def check_checkpoint_shape(loaded: torch.Tensor, expected: tuple, what: str = "") -> None:
    """The whole checkpoint tensor against the shape the module was built for, before a rank's slice is taken of
    it: ``narrow`` would drop extra rows or columns unseen (and ``copy_`` broadcasts a width-1 tensor)."""
    if tuple(loaded.shape) != tuple(expected):
        raise ValueError(f"shape mismatch{what}: the checkpoint tensor is {tuple(loaded.shape)}, the model expects "
                         f"{tuple(expected)}")


def _attach(param: nn.Parameter, loader) -> nn.Parameter:
    param.weight_loader = loader  # type: ignore[attr-defined]
    return param


def _fused(module: nn.Module, shard_ids: tuple) -> None:
    """Name the checkpoint tensors that fill a fused module's parameters together: ``LoopCausalLM.load_weights``
    checks that each of them came exactly once (with one missing, its rows would stay uninitialized)."""
    for p in (module.weight, module.bias):
        if p is not None:
            p.shard_ids = shard_ids  # type: ignore[attr-defined]


class ReplicatedLinear(nn.Module):
    def __init__(self, input_size: int, output_size: int, bias: bool = False):
        super().__init__()
        self.weight = _attach(nn.Parameter(torch.empty(output_size, input_size)), default_weight_loader)
        self.bias = _attach(nn.Parameter(torch.empty(output_size)), default_weight_loader) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return linear(x, self.weight, self.bias)


class ColumnParallelLinear(nn.Module):
    """Output dimension sharded across TP ranks."""

    def __init__(self, input_size: int, output_size: int, bias: bool = False):
        super().__init__()
        tp = self.tp_size = get_tp_size()
        self.tp_rank = get_tp_rank()  # (the rank the module was built for: its loaders take that shard)
        if output_size % tp:
            raise ValueError(f"{output_size} outputs cannot be shared out to {tp} tensor-parallel ranks")
        self.input_size = input_size
        self.output_size_per_rank = output_size // tp
        self.weight = _attach(
            nn.Parameter(torch.empty(self.output_size_per_rank, input_size)), self.weight_loader
        )
        self.bias = (
            _attach(nn.Parameter(torch.empty(self.output_size_per_rank)), self.weight_loader)
            if bias
            else None
        )

    def weight_loader(self, param: nn.Parameter, loaded: torch.Tensor, shard_id=None) -> None:
        n = param.shape[0]
        check_checkpoint_shape(loaded, (n * self.tp_size, *param.shape[1:]))
        default_weight_loader(param, loaded.narrow(0, self.tp_rank * n, n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return linear(x, self.weight, self.bias)


class MergedColumnParallelLinear(ColumnParallelLinear):
    """Several column-parallel outputs fused into one GEMM (e.g. gate_up_proj)."""

    def __init__(self, input_size: int, output_sizes: list[int], bias: bool = False):
        self.output_sizes = output_sizes
        if any(s % get_tp_size() for s in output_sizes):  # (each part is cut into equal shares: none left unfilled)
            raise ValueError(f"outputs {output_sizes} cannot be shared out to {get_tp_size()} tensor-parallel ranks")
        super().__init__(input_size, sum(output_sizes), bias)
        _fused(self, tuple(range(len(output_sizes))))

    def weight_loader(self, param: nn.Parameter, loaded: torch.Tensor, shard_id=None) -> None:
        if not isinstance(shard_id, int) or not 0 <= shard_id < len(self.output_sizes):
            raise ValueError(f"MergedColumnParallelLinear of {len(self.output_sizes)} parts needs a shard id "
                             f"0..{len(self.output_sizes) - 1}, got {shard_id!r}")
        tp = self.tp_size
        check_checkpoint_shape(loaded, (self.output_sizes[shard_id], *param.shape[1:]), f" in part {shard_id}")
        size = self.output_sizes[shard_id] // tp
        offset = sum(self.output_sizes[:shard_id]) // tp
        param.data.narrow(0, offset, size).copy_(loaded.narrow(0, self.tp_rank * size, size))


class QKVParallelLinear(ColumnParallelLinear):
    def __init__(self, hidden_size: int, head_dim: int, num_heads: int, num_kv_heads: int, bias: bool = False):
        tp = get_tp_size()
        if num_heads % tp or (num_kv_heads % tp and tp % num_kv_heads):
            raise ValueError(f"{num_heads} attention heads over {num_kv_heads} KV heads cannot be shared out to {tp} "
                             "tensor-parallel ranks")
        self.head_dim = head_dim
        self.num_heads = num_heads // tp
        # KV heads are replicated when there are fewer of them than TP ranks.
        self.num_kv_heads = max(1, num_kv_heads // tp)
        self.kv_replicas = max(1, tp // num_kv_heads)
        self.q_size = self.num_heads * head_dim
        self.kv_size = self.num_kv_heads * head_dim
        # rows of the checkpoint's q_proj and of its k_proj / v_proj (every rank's heads)
        self.total_q_size, self.total_kv_size = num_heads * head_dim, num_kv_heads * head_dim
        super().__init__(hidden_size, (self.q_size + 2 * self.kv_size) * tp, bias)
        _fused(self, ("q", "k", "v"))

    def weight_loader(self, param: nn.Parameter, loaded: torch.Tensor, shard_id=None) -> None:
        rank = self.tp_rank
        if shard_id == "q":
            offset, size, shard_rank, full = 0, self.q_size, rank, self.total_q_size
        elif shard_id == "k":
            offset, size, shard_rank, full = self.q_size, self.kv_size, rank // self.kv_replicas, self.total_kv_size
        elif shard_id == "v":
            offset, size, shard_rank = self.q_size + self.kv_size, self.kv_size, rank // self.kv_replicas
            full = self.total_kv_size
        else:
            raise ValueError(f"QKV shard id must be q/k/v, got {shard_id!r}")
        check_checkpoint_shape(loaded, (full, *param.shape[1:]), f" in {shard_id}_proj")
        param.data.narrow(0, offset, size).copy_(loaded.narrow(0, shard_rank * size, size))

    def split(self, qkv: torch.Tensor):
        return qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)


class PendingSum:
    """A row-parallel projection's partial whose all-reduce has not run yet. An RMSNorm that adds
    the residual takes it as it is, and the all-reduce, the residual add and the norm run as one
    kernel (``TensorParallel.all_reduce_add_norm``); ``x + y`` and ``materialize()`` give the sum
    first. Nothing else accepts it: a consumer that does not know it fails at once instead of
    reading a partial. (Made by ``RowParallelLinear`` only where ``TensorParallel.defers``.)"""

    __slots__ = ("group", "rank", "partial", "copied", "_sum")

    def __init__(self, group, rank: int, partial: torch.Tensor, copied=None):
        # copied: the overlapped all-reduce of eager forwards has put the peers' partials next to
        # this one already (``TensorParallel._row_parallel_overlapped``); what is left is the add
        self.group, self.rank, self.partial, self.copied, self._sum = group, rank, partial, copied, None

    def materialize(self) -> torch.Tensor:
        if self._sum is None:
            if self.copied is None:
                self._sum = self.group.all_reduce(self.rank, self.partial)
            else:
                self._sum = self.group.overlap_sum(self.rank, self.partial, self.copied)
        return self._sum

    def add_norm(self, residual: torch.Tensor, norm) -> tuple[torch.Tensor, torch.Tensor]:
        """``norm(sum, residual)``: (the normalized sum + residual, sum + residual)."""
        if self.copied is None:
            return self.group.all_reduce_add_norm(self.rank, self.partial, residual, norm)
        return self.group.overlap_add_norm(self.rank, self.partial, self.copied, residual, norm)

    def add_norm2(self, residual: torch.Tensor, first, second) -> tuple[torch.Tensor, torch.Tensor]:
        """``second(first(sum), residual)``: a sandwich norm on the sum (``layers/basic.norm_add_norm``)."""
        if self.copied is None:
            return self.group.all_reduce_add_norm2(self.rank, self.partial, residual, first, second)
        from simpleloop.layers.basic import norm_add_norm

        return norm_add_norm(self.materialize(), residual, first, second)

    def __add__(self, other):
        return self.materialize() + other

    def __radd__(self, other):
        return other + self.materialize()


class RowParallelLinear(nn.Module):
    """Input dimension sharded; partial results all-reduced."""

    def __init__(self, input_size: int, output_size: int, bias: bool = False):
        super().__init__()
        tp = self.tp_size = get_tp_size()
        self.tp_rank = get_tp_rank()
        self.tp_group = get_tp_group()  # where this rank's partial meets the others' (None: one rank)
        if input_size % tp:
            raise ValueError(f"{input_size} inputs cannot be shared out to {tp} tensor-parallel ranks")
        self.input_size_per_rank = input_size // tp
        self.weight = _attach(
            nn.Parameter(torch.empty(output_size, self.input_size_per_rank)), self.weight_loader
        )
        self.bias = _attach(nn.Parameter(torch.empty(output_size)), default_weight_loader) if bias else None

    def weight_loader(self, param: nn.Parameter, loaded: torch.Tensor, shard_id=None) -> None:
        n = param.shape[1]
        check_checkpoint_shape(loaded, (param.shape[0], n * self.tp_size))
        default_weight_loader(param, loaded.narrow(1, self.tp_rank * n, n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.tp_group is not None:  # the partials of all ranks summed (distributed/tensor_parallel.py)
            if self.bias is None and self.tp_group.defers(x):
                return PendingSum(self.tp_group, self.tp_rank, linear(x, self.weight))
            out = self.tp_group.row_parallel(self.tp_rank, x, self.weight)
        else:
            out = linear(x, self.weight)
        return out if self.bias is None else out + self.bias
