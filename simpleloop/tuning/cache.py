"""What the engine measures about the machine, kept across starts.

Two kinds of records live here: the kernel the first-use timing of ``kernels/gemm.py`` picked for
each decode-size GEMM shape, and the start-up measurements behind machine-dependent defaults
(``config/settings.py``: side-stream prefill, tokens per prefill forward). Each is measured once
per machine and reused by every later start, so a start-up skips the timing and every start of a
model on one machine runs the same kernels.

**Where.** One directory, ``SIMPLELOOP_CACHE_DIR``; by default ``$XDG_CACHE_HOME/simpleloop``, else
``~/.cache/simpleloop``. ``SIMPLELOOP_CACHE_DIR=off`` keeps nothing (every start measures again, as
before the cache existed). The files are small JSON (a few KB) and safe to delete at any time.

**Invalidation.** A file holds the records of one *identity*: what they depend on, hashed into its
name (``gemm-1f0c....json``). For the GEMM choices that is the GPU (model, compute capability, SMs,
memory, an MPS share), the driver, the CUDA runtime, the versions of the libraries whose kernels
compete (torch, FlashInfer, cuBLAS, CuTe DSL, Triton) and the code of the tuner; measured settings
add the engine's own source. A change of any of them names another file, so stale records are never
read: a new driver or library version measures again, and old files are simply not read any more.

**Never worse than without it.**

* A missing or unreadable file reads as empty; a corrupt one too, with one warning, and the next
  save replaces it.
* A record that no longer makes sense here (a kernel this build does not offer, a malformed
  value) is ignored and measured again (a GEMM choice: the new one replaces it).
* A save takes an exclusive lock on ``<file>.lock`` (at most a few seconds; then it gives up and
  the records are measured again at a later start), reads what is on disk, adds what it learned
  (a record already on disk stays: every later start reads the same one) and replaces the file
  atomically (a temporary file, then a rename): concurrent processes never see a half-written file
  and never drop each other's records. A file system without locks still gets the atomic rename.
* A directory that cannot be created or written turns saving off for the process, with one
  warning; nothing else changes.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import logging
import os
import sys
import tempfile
import time

logger = logging.getLogger(__name__)

CACHE_DIR_ENV = "SIMPLELOOP_CACHE_DIR"
FORMAT = 1  # of the files: a change of layout names other files
LOCK_TIMEOUT = 5.0  # seconds a save waits for another process's save
_OFF = ("", "0", "off", "none", "false")
_warned: set[str] = set()


def _warn_once(key: str, msg: str, *args) -> None:
    if key not in _warned:
        _warned.add(key)
        logger.warning(msg, *args)


def cache_dir() -> str | None:
    """The cache directory, or None when caching is off."""
    value = os.environ.get(CACHE_DIR_ENV)
    if value is not None:
        value = value.strip()
        if value.lower() in _OFF:
            return None
        return os.path.abspath(os.path.expanduser(value))
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "simpleloop")


def digest(obj) -> str:
    """16 hex digits of a stable hash of a JSON-able object."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


FA4_CACHE_ENV = "FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED"
FA4_CACHE_DIR_ENV = "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR"


def enable_fa4_cache() -> str | None:
    """Turn on FlashAttention 4's file cache of its compiled kernels, in ``<cache dir>/fa4``; the directory, or None.

    FA4 (``flash_attn.cute``) compiles each kernel configuration at its first call in a process, 2-3 s on B200,
    and keeps the result in memory only unless ``FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1`` (read once, when
    ``flash_attn.cute`` is imported: ``ModelRunner.__init__`` calls this before any FA4 import of the engine; a
    process that imported ``flash_attn.cute`` already keeps what it read, and this returns None). Its file cache keys an entry by
    FA4's whole in-memory key (the kernel configuration, dtypes, head dims, compute capability, the call's
    features) under a directory named by a hash of FA4's sources and the Python, CUTLASS DSL and TVM-FFI versions;
    an entry is the compiled module itself (the binary the compiling process ran), written under a temporary name
    and renamed into place under an exclusive file lock, and read under a shared one. The user's own
    ``FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED`` stays as it is (``0``: off), so does a set
    ``FLASH_ATTENTION_CUTE_DSL_CACHE_DIR``; ``SIMPLELOOP_CACHE_DIR=off`` leaves FA4's default (off). FA4 fails a
    call whose lock it cannot take, so a directory that cannot be created, or a file system without locks, leaves
    the cache off (with one warning)."""
    if FA4_CACHE_ENV in os.environ:
        return None
    base = cache_dir()
    if base is None:  # (SIMPLELOOP_CACHE_DIR=off: FA4's default also beside a directory of the user's)
        return None
    if "flash_attn.cute.cache_utils" in sys.modules:  # (FA4 read its switches at its import: too late to turn on)
        return None
    folder = os.environ.get(FA4_CACHE_DIR_ENV) or os.path.join(base, "fa4")
    try:
        import fcntl

        os.makedirs(folder, exist_ok=True)
        fd = os.open(os.path.join(folder, ".probe.lock"), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
    except (ImportError, OSError) as e:  # not POSIX, not writable, or no locks (every probe's lock is shared)
        _warn_once("fa4:" + folder, "FlashAttention 4's kernel cache stays off: %s (%s)", folder, e)
        return None
    os.environ[FA4_CACHE_DIR_ENV] = folder
    os.environ[FA4_CACHE_ENV] = "1"
    return folder


@functools.cache
def library_versions() -> dict:
    """Versions of the libraries whose kernels a measurement compares (None: not installed)."""
    from importlib import metadata

    out = {}
    for name in ("torch", "flashinfer-python", "flashinfer-jit-cache", "flashinfer-cubin", "nvidia-cublas",
                 "nvidia-cublas-cu12", "nvidia-cublas-cu13", "nvidia-cutlass-dsl", "triton"):
        try:
            out[name] = metadata.version(name)
        except Exception:  # noqa: BLE001 - not installed (or no metadata): part of the identity as None
            out[name] = None
    return out


@functools.cache
def _driver() -> str | None:
    try:
        import pynvml

        pynvml.nvmlInit()
        v = pynvml.nvmlSystemGetDriverVersion()
        return v.decode() if isinstance(v, bytes) else str(v)
    except Exception:  # noqa: BLE001 - no NVML: the CUDA driver API version below still separates drivers
        return None


@functools.cache
def device_identity(index: int) -> dict:
    """The GPU of ``index`` as far as its kernels' speed goes: model, compute capability, SMs
    (an MPS share reports fewer), memory, the driver and the CUDA runtime."""
    import torch

    p = torch.cuda.get_device_properties(index)
    try:
        api = torch._C._cuda_getDriverVersion()
    except Exception:  # noqa: BLE001
        api = None
    return {"gpu": p.name, "capability": [p.major, p.minor], "sms": p.multi_processor_count,
            "memory_gib": round(p.total_memory / 2**30), "driver": _driver(), "driver_api": api,
            "cuda": torch.version.cuda, "mps": os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE")}


@functools.cache
def source_digest(*paths: str) -> str:
    """Hash of these files' contents (the code that makes a kind of record)."""
    h = hashlib.sha256()
    for path in paths:
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


@functools.cache
def engine_digest() -> str:
    """Hash of the engine's source (Python and CUDA): measured settings depend on all of it."""
    import simpleloop

    root = os.path.dirname(os.path.abspath(simpleloop.__file__))
    h = hashlib.sha256()
    for folder, dirs, files in sorted(os.walk(root)):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for name in sorted(files):
            if name.endswith((".py", ".cu", ".cuh", ".cpp", ".h")):
                path = os.path.join(folder, name)
                h.update(os.path.relpath(path, root).encode())
                with open(path, "rb") as f:
                    h.update(f.read())
    return h.hexdigest()[:16]


@contextlib.contextmanager
def _locked(path: str):
    """An exclusive lock on ``path`` (yields False if it could not be had within LOCK_TIMEOUT).
    Without fcntl or on a file system without locks: no lock (the rename keeps files whole)."""
    try:
        import fcntl
    except ImportError:  # not POSIX
        yield True
        return
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    got = False
    try:
        deadline = time.monotonic() + LOCK_TIMEOUT
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                got = True
                break
            except BlockingIOError:
                if time.monotonic() > deadline:
                    break
                time.sleep(0.02)
            except OSError:  # ENOLCK / EOPNOTSUPP: the file system has no locks
                got = None
                break
        yield got is not False
    finally:
        if got:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


class RecordFile:
    """The records of one kind and identity: ``<cache dir>/<kind>-<digest(identity)>.json``.

    ``get`` reads the file once (lazily) and answers from memory; ``put`` keeps a record for the
    next ``save``, which merges it into the file under the lock: a record already on disk stays
    (every later start reads the one the first measurement wrote), unless ``put`` was told to
    replace it (a measurement made on purpose, ``scripts/measure_settings.py``; a GEMM choice timed
    again because its record could not be used here)."""

    def __init__(self, kind: str, identity: dict):
        self.kind = kind
        self.identity = {"format": FORMAT, "kind": kind, **identity}
        self.key = digest(self.identity)
        root = cache_dir()
        self.path = None if root is None else os.path.join(root, f"{kind}-{self.key}.json")
        self._records: dict | None = None
        self.pending: dict = {}
        self._replace: set[str] = set()  # pending keys that overwrite the disk's record
        self.status = "off" if self.path is None else "unread"  # missing / ok / corrupt / unreadable
        self.saved = 0  # records this process added to the file

    def _read(self) -> tuple[dict, str]:
        try:
            with open(self.path) as f:
                data = json.load(f)
        except FileNotFoundError:
            return {}, "missing"
        except (OSError, UnicodeDecodeError) as e:
            _warn_once(self.path, "cannot read the cache file %s (%s): measuring again", self.path, e)
            return {}, "unreadable"
        except ValueError:
            _warn_once(self.path, "the cache file %s is corrupt: measuring again (it is replaced at the next save)",
                       self.path)
            return {}, "corrupt"
        if (not isinstance(data, dict) or data.get("identity") != self.identity
                or not isinstance(data.get("records"), dict)):
            _warn_once(self.path, "the cache file %s does not hold this identity's records: measuring again", self.path)
            return {}, "corrupt"
        return data["records"], "ok"

    def records(self) -> dict:
        if self._records is None:
            self._records, self.status = ({}, "off") if self.path is None else self._read()
        return self._records

    def get(self, key: str):
        if key in self.pending:
            return self.pending[key]
        return self.records().get(key)

    def put(self, key: str, value, replace: bool = False) -> None:
        if self.path is not None:
            self.pending[key] = value
            if replace:
                self._replace.add(key)

    def save(self) -> bool:
        """Merge the pending records into the file. True if they are on disk (or nothing was pending)."""
        if not self.pending or self.path is None:
            return True
        folder = os.path.dirname(self.path)
        try:
            os.makedirs(folder, exist_ok=True)
            with _locked(self.path + ".lock") as ok:
                if not ok:
                    logger.info("the cache file %s is locked by another process: not saved this time", self.path)
                    return False
                disk, _ = self._read()
                merged = {**self.pending, **disk}  # a record already on disk stays ...
                merged.update({k: v for k, v in self.pending.items() if k in self._replace})  # ... unless replaced
                fd, tmp = tempfile.mkstemp(dir=folder, prefix=f".{os.path.basename(self.path)}.", suffix=".tmp")
                try:
                    with os.fdopen(fd, "w") as f:
                        json.dump({"identity": self.identity, "records": merged, "updated": time.time()}, f,
                                  indent=0, sort_keys=True)
                        f.write("\n")
                    os.replace(tmp, self.path)
                except BaseException:
                    with contextlib.suppress(OSError):
                        os.unlink(tmp)
                    raise
        except OSError as e:
            _warn_once(folder, "cannot write the cache directory %s (%s): measurements are not kept "
                       "(set SIMPLELOOP_CACHE_DIR to a writable directory, or to 'off')", folder, e)
            self.path = None
            return False
        self.saved += sum(1 for k in self.pending if k not in disk or k in self._replace)
        self._records = merged
        self.pending = {}
        self._replace = set()
        return True
