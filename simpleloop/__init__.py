# The environment variables' former names (before the rename to SimpleLoop) still work for now, with one warning
# per process (_env_compat.py). First: before the tuning profile and the kernel modules read any switch.
from simpleloop import _env_compat

_env_compat.bridge()

# A tuning profile's environment switches must be set before the kernel modules are imported
from simpleloop.tuning import bootstrap as _tuning_bootstrap

_tuning_bootstrap.load()

# (FlashAttention 4's file cache of compiled kernels: turned on by an engine's start, ModelRunner.__init__,
# not by this import, which training and scripts share: tuning/cache.py enable_fa4_cache)

# The engine's names are imported on first use (PEP 562): ``import simpleloop.bench`` in a baseline engine's
# environment (vLLM, SGLang) must not import our engine, torch extensions or kernels.
_EXPORTS = {
    "Engine": "simpleloop.entrypoints.engine",
    "ServerArgs": "simpleloop.config.server_args",
    "SamplingParams": "simpleloop.managers.io_struct",
}

__all__ = ["Engine", "ServerArgs", "SamplingParams"]
__version__ = "0.0.1"


def __getattr__(name: str):
    if name in _EXPORTS:
        import importlib

        value = getattr(importlib.import_module(_EXPORTS[name]), name)
        globals()[name] = value  # (a later assignment, e.g. tuning/measure.py's wrapper, still wins)
        return value
    raise AttributeError(f"module 'simpleloop' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))
