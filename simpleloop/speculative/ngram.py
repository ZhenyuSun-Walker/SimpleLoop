"""Prompt-lookup / n-gram drafting: copy what followed the latest earlier occurrence
of the current suffix. Model-free, so it doubles as the reference SpecWorker."""

from __future__ import annotations

from simpleloop.speculative.base import SpecWorker, register_spec_algorithm


@register_spec_algorithm("ngram")
class NgramWorker(SpecWorker):
    def __init__(self, runner, args):
        super().__init__(runner, args)
        self.max_n = args.speculative_ngram_max_n
        self.min_n = args.speculative_ngram_min_n

    def propose(self, reqs):
        return [self._lookup(r.fill_ids, self.max_draft_len(r)) for r in reqs]

    def _lookup(self, toks: list[int], k: int) -> list[int]:
        if k <= 0:
            return []
        for n in range(self.max_n, self.min_n - 1, -1):
            if len(toks) <= n:
                continue
            pattern = toks[-n:]
            for start in range(len(toks) - n - 1, -1, -1):
                if toks[start : start + n] == pattern:
                    return toks[start + n : start + n + k]
        return []
