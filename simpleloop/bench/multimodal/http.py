"""Image chat over HTTP: the http suite (``text/http.py``) with ``--images DIR``: every request one user message
with an image of DIR and a question, against a running OpenAI-compatible server.

  python -m simpleloop.bench multimodal speed http --base-url URL --images DIR [--image-size WxH] [--mode online] ...
  (python scripts/bench_http.py --images DIR takes the same arguments)
"""

from __future__ import annotations

from ..text import http as _http


def main(argv=None):
    return _http.main(argv, track="multimodal")


if __name__ == "__main__":
    main()
