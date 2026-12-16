"""One result schema for every suite: JSON lines, one record per measured cell or scored task.

A record is a flat JSON object. The suite's own fields (cell keys such as ``batch`` / ``input_len`` /
``mode`` / ``task``, and metrics such as ``decode_tok_s`` / ``ttft_p99_ms`` / ``acc``) keep the names the
scripts have always written, so readers of older result files keep working; every record adds the shared
fields below. ``registry.SUITES`` says which fields are a suite's cell keys and which its metrics.

=================  =====================================================================================
``schema``         ``SCHEMA`` (the version of this layout)
``track``          ``text`` or ``multimodal``
``kind``           ``speed`` or ``accuracy``
``suite``          the suite's name (``throughput``, ``serving``, ``images``, ``accuracy``, ...)
``model``          the checkpoint directory's name
``engine``         ``simpleloop``, ``vllm`` or ``sglang``
``engine_version`` the engine's package version (ours: the package's, plus ``commit`` / ``tree``)
``gpu``            the device name (``NVIDIA B200``), ``gpu_count``
``host``, ``job``  the node and the PBS job id (if any)
``commit``         the repository's git commit (short; ``+dirty`` with local changes), or null
``tree``           a digest of the package's sources (identifies a checkout without git)
``time``           when the record was written (UTC, ISO 8601)
``settings``       the run's arguments (workload and engine settings), as given on the command line
=================  =====================================================================================

Speed metrics are tok/s, req/s and milliseconds; accuracy metrics are fractions in [0, 1] with ``n`` items
(``items``: each item's correctness as a string of 0 / 1, with ``--per-item``).
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import socket
import subprocess
import sys

SCHEMA = "bench-v1"
SHARED = ("schema", "track", "kind", "suite", "model", "engine", "engine_version", "gpu", "gpu_count", "host", "job",
          "commit", "tree", "time", "settings")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PACKAGE = os.path.join(REPO, os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_CACHE: dict = {}


def _run(cmd: list[str], timeout: float = 10.0) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def gpu_info() -> tuple[str | None, int]:
    """(name of the first visible GPU, number of visible GPUs), without initializing CUDA in this process
    when it has not been (vLLM and SGLang start worker processes that must initialize it themselves)."""
    if "gpu" in _CACHE:
        return _CACHE["gpu"]
    name, count = None, 0
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_initialized():
            name, count = torch.cuda.get_device_name(0), torch.cuda.device_count()
    except Exception:  # noqa: BLE001 - informational only
        pass
    if name is None:
        visible = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
        cmd = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
        out = _run(cmd + (["-i", visible[0]] if visible else []))
        if out:
            name = out.splitlines()[0].strip()
            count = len(visible) if visible else len((_run(cmd) or "").splitlines())
    _CACHE["gpu"] = (name, count)
    return _CACHE["gpu"]


def commit() -> str | None:
    """The repository's git commit (short), ``+dirty`` with uncommitted changes; None outside git."""
    if "commit" not in _CACHE:
        head = _run(["git", "-C", REPO, "rev-parse", "--short=12", "HEAD"])
        if head:
            dirty = _run(["git", "-C", REPO, "status", "--porcelain", "--untracked-files=no"])
            head += "+dirty" if dirty else ""
        _CACHE["commit"] = head
    return _CACHE["commit"]


def tree_digest() -> str | None:
    """12 hex digits of SHA-256 over the package's source files (paths and contents): equal digests,
    equal code, also in checkouts without git."""
    if "tree" not in _CACHE:
        h = hashlib.sha256()
        found = False
        for root, dirs, files in os.walk(PACKAGE):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            for f in sorted(files):
                if f.endswith((".py", ".cu", ".cuh")):
                    p = os.path.join(root, f)
                    h.update(os.path.relpath(p, PACKAGE).encode() + b"\0")
                    with open(p, "rb") as fh:
                        h.update(fh.read())
                    found = True
        _CACHE["tree"] = h.hexdigest()[:12] if found else None
    return _CACHE["tree"]


def engine_version(engine: str) -> str | None:
    """The engine's package version, read from its loaded module or its installed metadata (no import)."""
    from .common import OURS

    if engine == OURS:
        return getattr(sys.modules.get(__package__.split(".")[0]), "__version__", None)
    mod = sys.modules.get(engine)
    if getattr(mod, "__version__", None):
        return mod.__version__
    try:
        from importlib import metadata

        return metadata.version(engine)
    except Exception:  # noqa: BLE001 - not installed here
        return None


# arguments that hold credentials: recorded only as set or not (result files are shared and compared)
SECRET_SETTINGS = frozenset({"api_key", "token", "hf_token", "password", "secret"})
_URL_USERINFO = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*://)[^/@\s]*@")


def jsonable(settings) -> dict:
    """The run's arguments as a JSON object (``argparse.Namespace`` or dict; other values as strings).
    Credentials are left out: an argument named in ``SECRET_SETTINGS`` reads ``"<redacted>"`` when it was
    set, and a URL loses its ``user:password@`` part."""
    d = vars(settings) if not isinstance(settings, dict) else settings
    out = {}
    for k, v in d.items():
        if k in SECRET_SETTINGS and v is not None:
            out[k] = "<redacted>"
            continue
        if isinstance(v, str):
            v = _URL_USERINFO.sub(r"\1", v)
        try:
            json.dumps(v)
            out[k] = v
        except (TypeError, ValueError):
            out[k] = repr(v)
    return out


def stamp(row: dict, *, track: str, kind: str, suite: str, engine: str | None = None, model: str | None = None,
          settings=None) -> dict:
    """``row`` (a suite's cell keys and metrics) with the shared fields. The row's own ``model`` / ``engine``
    are kept when it has them."""
    gpu, count = gpu_info()
    if engine is None:
        engine = row.get("engine")
    if model is not None:
        model = os.path.basename(str(model).rstrip("/"))
    out = dict(schema=SCHEMA, track=track, kind=kind, suite=suite, model=row.get("model", model),
               engine=row.get("engine", engine), engine_version=engine_version(engine or ""), gpu=gpu, gpu_count=count,
               host=socket.gethostname(), job=os.environ.get("PBS_JOBID"), commit=commit(), tree=tree_digest(),
               time=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
    out.update({k: v for k, v in row.items() if k not in ("model", "engine")})
    if settings is not None:
        out["settings"] = jsonable(settings)
    return out


def append(path: str | None, records) -> None:
    """Append records to a JSON-lines file (nothing without a path)."""
    if not path:
        return
    with open(path, "a") as f:
        for r in [records] if isinstance(records, dict) else records:
            f.write(json.dumps(r) + "\n")


def read(paths) -> list[dict]:
    """Every record of the JSON-lines files (blank lines and lines that are not JSON objects skipped)."""
    out = []
    for p in [paths] if isinstance(paths, str) else paths:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if isinstance(r, dict):
                    out.append(r)
    return out
