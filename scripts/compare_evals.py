"""Paired comparison of two per-item accuracy results: ``python -m simpleloop.bench compare``.

A thin wrapper over the benchmark framework (``simpleloop/bench/compare.py``): the same arguments, output and result
files as before; ``--help`` lists the arguments. Names other scripts import from here are re-exported.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from simpleloop.bench.compare import *  # noqa: E402,F401,F403  (the names harnesses import from this script)
from simpleloop.bench.compare import main  # noqa: E402

if __name__ == "__main__":  # (SGLang's spawned scheduler re-imports the main module: nothing runs on import)
    main()
