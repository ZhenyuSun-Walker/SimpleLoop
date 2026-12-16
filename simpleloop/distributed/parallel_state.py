"""Tensor-parallel state of the process.

One process runs every rank (``distributed/tensor_parallel.py``). A rank's model is built
while ``building_rank`` names the rank; the sharded layers (``layers/linear.py``) remember
their rank and their group at construction, so nothing global is consulted when weights load
or a forward runs, and engines with and without tensor parallelism can share a process.
"""

from __future__ import annotations

import contextlib

_RANK = 0
_SIZE = 1
_GROUP = None  # the TensorParallel whose rank is being built


@contextlib.contextmanager
def building_rank(rank: int, size: int, group=None):
    """Modules constructed inside belong to ``rank`` of ``size`` (and to ``group``, whose
    ``all_reduce(rank, x)`` their row-parallel projections call)."""
    global _RANK, _SIZE, _GROUP
    prev = (_RANK, _SIZE, _GROUP)
    _RANK, _SIZE, _GROUP = rank, size, group
    try:
        yield
    finally:
        _RANK, _SIZE, _GROUP = prev


def get_tp_rank() -> int:
    return _RANK


def get_tp_size() -> int:
    return _SIZE


def get_tp_group():
    return _GROUP
