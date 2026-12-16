"""Chain verification (greedy match, or speculative sampling for deterministic drafts).

For a draft token d_j proposed deterministically (q = one-hot), standard speculative
sampling accepts with probability p(d_j) and otherwise samples from p with d_j
removed, which leaves the output distribution exactly p.
"""

from __future__ import annotations

import torch

from simpleloop.layers.sampler import Sampler, SamplingBatchInfo


def verify_chain(
    sampler: Sampler,
    logits: torch.Tensor,
    drafts: list[list[int]],
    info: SamplingBatchInfo,
) -> list[tuple[list[int], list[float]]]:
    """``logits`` has ``len(d) + 1`` rows per request: row j predicts the token after
    ``[last, d_0..d_{j-1}]``. Returns accepted tokens (+ bonus) and raw logprobs."""
    logits = logits.float()
    logp = torch.log_softmax(logits, dim=-1)
    top = logits.argmax(dim=-1)
    repeats = [len(d) + 1 for d in drafts]
    if info.is_all_greedy:
        # one transfer for the whole batch: every row's argmax and its log-probability
        host = torch.stack((top.double(), logp.gather(1, top[:, None])[:, 0].double())).tolist()
        argmax, top_lp = [int(t) for t in host[0]], host[1]
        results, off = [], 0
        for draft in drafts:
            n = 1
            while n <= len(draft) and argmax[off + n - 1] == draft[n - 1]:
                n += 1  # the draft token matched: the next row is valid too
            results.append((argmax[off : off + n], top_lp[off : off + n]))
            off += len(draft) + 1
        return results
    argmax = top.tolist()
    probs = sampler.probs(logits, info.expand(repeats))
    greedy = (info.temperatures[:, 0] == 0).tolist()

    results = []
    off = 0
    for i, draft in enumerate(drafts):
        toks: list[int] = []
        for j in range(len(draft) + 1):
            row = off + j
            if greedy[i]:
                tok = argmax[row]
                toks.append(tok)
                if j < len(draft) and tok == draft[j]:
                    continue
                break
            p = probs[row]
            if j < len(draft):
                # A draft id past the logits' width (an n-gram draft copies prompt ids, and a model may embed more
                # ids than it outputs: Inkling 2 Mini) has probability 0: rejected, after the draw any draft takes
                # (indexing ``p`` with it failed the round). Greedy rows never match it (an argmax is inside).
                inside = draft[j] < p.numel()
                if sampler.uniform(1, p.device).item() < (p[draft[j]].item() if inside else 0.0):
                    toks.append(draft[j])
                    continue
                residual = p.clone()
                if inside:
                    residual[draft[j]] = 0.0
                total = residual.sum()
                tok = int(residual.argmax()) if total <= 0 else int(sampler.sample_from_probs((residual / total)[None])[0])
            else:
                tok = int(sampler.sample_from_probs(p[None])[0])
            toks.append(tok)
            break
        lps = [float(logp[off + j, t]) for j, t in enumerate(toks)]
        results.append((toks, lps))
        off += len(draft) + 1
    return results
