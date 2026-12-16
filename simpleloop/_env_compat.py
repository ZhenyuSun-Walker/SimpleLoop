"""The environment variables' former names still work, for now (deprecated).

Until the project was renamed SimpleLoop (2026-12) it was called sglang-loop, and its environment variables were
``SGLANG_LOOP_*``; they are ``SIMPLELOOP_*`` now. Job scripts written before the rename set variables under the
old names (for example the GEMM choice that an identity check pins), and a setting ignored without a word would
change what such a job measures. So for now an old name still works, loudly:

* ``bridge()``, the first thing ``import simpleloop`` does, copies every ``SGLANG_LOOP_<X>`` whose
  ``SIMPLELOOP_<X>`` is unset to the new name, and logs one warning per process that names them. A new name that
  is set wins (the old one is then ignored). The old names stay in the environment, so child processes that run
  a tree from before the rename still read them; the copies reach child processes too, which therefore do not
  warn again.
* ``profile_name()`` reads an old name in a tuning profile written before the rename as the new one
  (``tuning/bootstrap.py``), with one warning per name.

The old names will stop working in a later release. Standard library only: this runs before anything else of the
package is imported. (The rename left this file's old names in place.)
"""

from __future__ import annotations

import logging
import os

OLD_PREFIX = "SGLANG_LOOP_"
NEW_PREFIX = "SIMPLELOOP_"

logger = logging.getLogger(__name__)
_warned: set[str] = set()


def current_name(name: str) -> str:
    """A variable's name today: an old-prefix name with the new prefix, any other name as it is."""
    return NEW_PREFIX + name[len(OLD_PREFIX):] if name.startswith(OLD_PREFIX) else name


def _warn(names: list[str], where: str) -> None:
    fresh = [n for n in names if n not in _warned]
    if fresh:
        _warned.update(fresh)
        logger.warning("SimpleLoop: %s sets %s, the former name%s (deprecated; read for now): use %s",
                       where, ", ".join(fresh), "s" if len(fresh) > 1 else "",
                       ", ".join(current_name(n) for n in fresh))


def bridge(environ=None) -> dict[str, str]:
    """Copy every old-prefix variable whose new name is unset to the new name, with one warning per process;
    returns {old name: new name} of the copies made. ``environ``: the mapping to work on (``os.environ``)."""
    env = os.environ if environ is None else environ
    copied = {}
    for old in sorted(k for k in env if k.startswith(OLD_PREFIX)):
        new = current_name(old)
        if new not in env:
            env[new] = env[old]
            copied[old] = new
    if copied:
        _warn(list(copied), "the environment")
    return copied


def profile_name(name: str, path: str) -> str:
    """The name under which a tuning profile's variable is set today, with one warning for an old name."""
    new = current_name(name)
    if new != name:
        _warn([name], f"the tuning profile {path}")
    return new
