"""``python -m simpleloop.bench``: see ``cli.py``."""

from simpleloop.bench.cli import main

if __name__ == "__main__":  # (SGLang's spawned scheduler re-imports the main module: nothing runs on import)
    main()
