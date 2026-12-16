"""Statistics every speed suite shares: percentiles, request latencies, decode rates."""

from __future__ import annotations

import statistics


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))]


def latency_stats(arrivals: list[float], token_times: list[list[float]]) -> dict:
    """TTFT, inter-token latency (between consecutive tokens of a request) and end-to-end latency: mean,
    p50 / p90 / p99 in ms, from each request's arrival and the times its tokens reached the caller."""
    ttft = [ts[0] - t0 for t0, ts in zip(arrivals, token_times) if ts]
    itl = [b - a for ts in token_times for a, b in zip(ts, ts[1:])]
    e2e = [ts[-1] - t0 for t0, ts in zip(arrivals, token_times) if ts]
    out = {}
    for name, xs in (("ttft", ttft), ("itl", itl), ("e2e", e2e)):
        out[f"{name}_mean_ms"] = 1000 * statistics.fmean(xs) if xs else float("nan")
        for q in (50, 90, 99):
            out[f"{name}_p{q}_ms"] = 1000 * pct(xs, q)
    return out


def decode_rate(batch: int, output_len: int, t_prefill: float, t_full: float) -> float | None:
    """Decode tok/s of a full run and a prefill-only run of the same prompts: B * (OUT - 1) / (t_full - t_prefill).
    None (not measured) when there is no decode step (OUT < 2) or the full run was not slower than the prefill-only
    one (a noisy pair: a rate from it would be arbitrarily high)."""
    if output_len < 2 or not t_full > t_prefill:
        return None
    return batch * (output_len - 1) / (t_full - t_prefill)


def decode_rates(batch: int, output_len: int, t_pre_runs: list[float],
                 t_full_runs: list[float]) -> tuple[float | None, float | None]:
    """(default protocol, best-of-N) decode tok/s from the walls of prefill-only runs and full
    runs, in the order they ran: the default protocol takes the best of the first two prefill
    runs and the first full run; best-of-N takes the best of each (``decode_rate``: None where
    the pair measures no decode)."""
    return (decode_rate(batch, output_len, min(t_pre_runs[:2]), t_full_runs[0]),
            decode_rate(batch, output_len, min(t_pre_runs), min(t_full_runs)))


def cell_stats(times: list[list[float]], n_out: int) -> dict:
    """Latencies of one burst (every request arrived at 0). The steady window runs from the last first token to the
    last token: ``window_tokens`` tokens arrived in its ``window_s`` seconds. ``decode_tok_s`` (B / ``itl_steady``)
    is the decode rate of the whole burst only when all B requests were still decoding when the window opened
    (``concurrent`` = B); otherwise, or without a gap to measure, it is None and the window's own counts stand."""
    firsts = sorted(ts[0] for ts in times)
    last_first = firsts[-1]
    end = max(ts[-1] for ts in times)
    steady = [b - a for ts in times for a, b in zip(ts, ts[1:]) if a >= last_first]
    gaps = [b - a for ts in times for a, b in zip(ts, ts[1:])]
    concurrent = sum(1 for ts in times if ts[0] <= last_first <= ts[-1])
    itl_steady = statistics.median(steady) if steady else None
    out = dict(ttft_first_ms=1000 * firsts[0], ttft_p50_ms=1000 * firsts[len(firsts) // 2], ttft_max_ms=1000 * last_first,
               itl_p50_ms=1000 * statistics.median(gaps) if gaps else float("nan"),
               itl_p99_ms=1000 * pct(gaps, 99) if gaps else float("nan"),
               itl_steady_ms=1000 * itl_steady if itl_steady is not None else float("nan"),
               steady_gaps=len(steady), concurrent=concurrent,
               e2e_max_ms=1000 * end,
               window_tokens=sum(1 for ts in times for t in ts if t > last_first), window_s=end - last_first,
               decode_tok_s=len(times) / itl_steady if itl_steady and concurrent == len(times) else None)
    return out
