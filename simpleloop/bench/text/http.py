"""High-concurrency benchmark over HTTP: the workloads of the serving suite (``bench_serving.py``) against a
running OpenAI-compatible server (``simpleloop.launch_server``, ``vllm serve``, SGLang's server).

  python -m simpleloop.bench text speed http --base-url http://127.0.0.1:30000 --mode offline|prefix|online
      [--num-prompts 1024] [--input-len 1024] [--output-len 256] [--max-running 256] ...
  python -m simpleloop.bench multimodal speed http --images DIR ...     (image chat, below)
  (python scripts/bench_http.py takes the same arguments)

The client sends token prompts to ``/v1/completions`` with ``stream`` and reads the events as
they arrive, one connection per request (plain asyncio sockets: no HTTP library between the
clock and the socket). Every event carries the choice's token count (``stream_options``'
``continuous_usage_stats``), so a token's time is the arrival of the event that first counts it.
TTFT, ITL and end-to-end latency are measured from a request's scheduled arrival, output tok/s
over the whole run: what the serving suite reports for an engine driven in process.

Same token prompts, lengths and warm-up as the serving suite with the same arguments and seed
(``--vocab`` or ``--model-dir`` sizes the random tokens when the server is not SimpleLoop's). The
server enforces the bound on running requests (``--max-running`` here only sizes the warm-up).

With ``--images DIR`` (a model that takes images) every request is a chat completion instead: one
user message with an image from DIR (``image_url``, a JPEG data URL; resized to ``--image-size``
when given; each request its own image while DIR has enough) and a question, the output lengths
those of the workload. Both servers render the chat template and expand the image themselves.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import ssl
import time
import urllib.parse
import urllib.request

from .. import schema
from ..workloads import QUESTIONS, image_urls
from . import serving as B  # (workloads and statistics)

_COUNT = re.compile(rb'"completion_tokens":\s*(\d+)')
_ERROR = re.compile(rb'"error"\s*:')
SUITE = dict(track="text", kind="speed", suite="http")

__all__ = ["B", "get_json", "Client", "QUESTIONS", "image_urls", "server_counters", "parser", "main", "SUITE"]


def get_json(url: str, key: str | None = None, timeout: float = 10.0):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def split_base_url(url: str) -> tuple[str, int, bool, str]:
    """``--base-url`` as (host, port, TLS, path prefix). Only http and https: the requests go where the
    probes (``get_json``, which takes the whole URL) went, encrypted when the URL says so."""
    u = urllib.parse.urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError(f"--base-url must be an http:// or https:// URL, got {url!r}")
    tls = u.scheme == "https"
    return u.hostname, u.port or (443 if tls else 80), tls, u.path.rstrip("/")


class Client:
    def __init__(self, a):
        self.host, self.port, tls, prefix = split_base_url(a.base_url)
        self.ssl = ssl.create_default_context() if tls else None
        self.a = a
        path = prefix + ("/v1/chat/completions" if getattr(a, "images", None) else "/v1/completions")
        self.head = (f"POST {path} HTTP/1.1\r\nHost: {self.host}:{self.port}\r\nContent-Type: application/json\r\n"
                     + (f"Authorization: Bearer {a.api_key}\r\n" if a.api_key else "") + "Connection: close\r\n")
        self.errors: list[str] = []
        self.connect: list[float] = []  # seconds each connection took to open
        self.sent = 0.0  # when the last request had been written (seconds since the run's start)

    def body(self, prompt, n_out: int, temperature: float) -> bytes:
        a = self.a
        d = {"model": a.model, "max_tokens": n_out, "temperature": temperature, "stream": True,
             "stream_options": {"include_usage": True, "continuous_usage_stats": True}}
        if isinstance(prompt, tuple):  # (data URL, question): a chat message with an image
            d["messages"] = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": prompt[0]}},
                                                          {"type": "text", "text": prompt[1]}]}]
        else:
            d["prompt"] = prompt
        if a.stop_ids is None:
            d["ignore_eos"] = True
        else:
            d["stop_token_ids"] = list(a.stop_ids)
        d.update(a.extra)
        return json.dumps(d, separators=(",", ":")).encode()

    async def one(self, prompt: list[int], n_out: int, temperature: float, t0: float, times: list[float]) -> None:
        """One streamed request; ``times`` gets a timestamp (seconds since ``t0``) per output token."""
        body = self.body(prompt, n_out, temperature)
        t_conn = time.perf_counter()
        reader, writer = await asyncio.open_connection(self.host, self.port, limit=1 << 20, ssl=self.ssl)
        self.connect.append(time.perf_counter() - t_conn)
        try:
            writer.write(self.head.encode() + b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
            self.sent = max(self.sent, time.perf_counter() - t0)
            status = await reader.readline()
            chunked = False
            while True:
                line = await reader.readline()
                if line in (b"\r\n", b"\n", b""):
                    break
                if line.lower().startswith(b"transfer-encoding:") and b"chunked" in line.lower():
                    chunked = True
            if b" 200" not in status:
                rest = await reader.read()
                self.errors.append(f"{status.decode().strip()} {rest[:300]!r}")
                return
            buf = b""
            while True:
                if chunked:
                    size = await reader.readline()
                    if not size:
                        break
                    n = int(size.split(b";")[0], 16)
                    if n == 0:
                        break
                    data = (await reader.readexactly(n + 2))[:-2]
                else:
                    data = await reader.read(65536)
                    if not data:
                        break
                now = time.perf_counter() - t0
                buf = buf + data if buf else data
                end = buf.rfind(b"\n\n")
                if end == -1:
                    continue
                events, buf = buf[:end], buf[end + 2:]
                counts = _COUNT.findall(events)
                if counts:
                    n_tok = int(counts[-1])
                    if n_tok > len(times):
                        times.extend([now] * (n_tok - len(times)))
                elif _ERROR.search(events):
                    self.errors.append(events[:300].decode(errors="replace"))
        finally:
            writer.close()

    async def run(self, prompts, out_lens, temperature, arrivals):
        times: list[list[float]] = [[] for _ in prompts]
        loop = asyncio.get_running_loop()
        base = loop.time()
        t0 = time.perf_counter()

        async def at(i):
            delay = base + arrivals[i] - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)
            await self.one(prompts[i], out_lens[i], temperature, t0, times[i])

        await asyncio.gather(*(at(i) for i in range(len(prompts))))
        return time.perf_counter() - t0, times


def server_counters(a) -> dict | None:
    """SimpleLoop's own counters (None for another server): the scheduler's and both hand-overs'."""
    try:
        d = get_json(a.base_url + "/get_server_info", a.api_key)
        return {**d["stats"], **{"http_" + k: v for k, v in d["http"].items()}}
    except Exception:  # noqa: BLE001 - another server
        return None


def parser() -> argparse.ArgumentParser:
    from ..common import OURS, int_list

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://127.0.0.1:30000")
    p.add_argument("--api-key", default=None)
    p.add_argument("--model", default=None, help="the served model name (default: the first of /v1/models)")
    p.add_argument("--engine", default=OURS, help="a label for the RESULT line: which server this is")
    p.add_argument("--vocab", type=int, default=None, help="vocabulary size for random tokens (default: the server's "
                   "/get_model_info, else --model-dir's config.json)")
    p.add_argument("--model-dir", default=None)
    p.add_argument("--mode", default="offline", choices=["offline", "prefix", "online"])
    p.add_argument("--num-prompts", type=int, default=1024)
    p.add_argument("--input-len", type=int, default=1024)
    p.add_argument("--output-len", type=int, default=256)
    p.add_argument("--range-ratio", type=float, default=1.0)
    p.add_argument("--prompts-file", default=None)
    p.add_argument("--stop-at-eos", action="store_true")
    p.add_argument("--stop-token-ids", default=None, type=int_list)
    p.add_argument("--prefix-len", type=int, default=1024)
    p.add_argument("--suffix-len", type=int, default=0)
    p.add_argument("--num-groups", type=int, default=64)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--request-rate", type=float, default=8.0)
    p.add_argument("--temperature", type=float, default=None, help="default: 0 (greedy), 1 in prefix mode")
    p.add_argument("--max-running", type=int, default=256, help="the server's bound (sizes the warm-up)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--extra-body", default="{}", help="JSON merged into every request body (a server's own fields)")
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--timeline", type=float, default=0.0, help="print the tokens received per window of this many seconds")
    p.add_argument("--json-out", default=None, help="append the result record (JSON lines)")
    p.add_argument("--tag", default="")
    p.add_argument("--images", default=None, help="a folder of images: chat requests with one image each (see above)")
    p.add_argument("--image-size", default=None, help="with --images: resize every image to WxH")
    return p


def main(argv=None, track: str = "text"):
    p = parser()
    a = p.parse_args(argv)
    if track == "multimodal" and not a.images:
        p.error("the multimodal http suite needs --images DIR")
    try:
        split_base_url(a.base_url)
    except ValueError as e:
        p.error(str(e))
    a.base_url = a.base_url.rstrip("/")  # (the probes append /v1/...)
    a.extra = json.loads(a.extra_body)
    if a.temperature is None:
        a.temperature = 1.0 if a.mode == "prefix" else 0.0
    if a.prompts_file and a.mode == "prefix":
        p.error("--prompts-file: offline and online modes only")
    a.stop_ids = None
    if a.stop_at_eos:
        a.stop_ids = a.stop_token_ids or (B.load_prompts_file(a.prompts_file).get("eos_token_ids") if a.prompts_file else None)
        if not a.stop_ids:
            p.error("--stop-at-eos needs stop token ids: a prompts file with eos_token_ids, or --stop-token-ids")
    if a.model is None:
        a.model = get_json(a.base_url + "/v1/models", a.api_key)["data"][0]["id"]
    info = ""
    if a.vocab is None:
        if a.model_dir:
            cfg = json.load(open(os.path.join(a.model_dir, "config.json")))
            a.vocab = cfg.get("vocab_size") or cfg["text_config"]["vocab_size"]
        else:
            mi = get_json(a.base_url + "/get_model_info", a.api_key)
            a.vocab = mi["vocab_size"]
            info = f"{mi.get('model_class')} depth={mi['loops']['default']} policy={mi['kv_policy']}"
    try:
        import uvloop

        run = uvloop.run
        info += "  client=uvloop"
    except ImportError:
        run = asyncio.run
        info += "  client=asyncio"

    client = Client(a)
    if a.images:
        urls = image_urls(a.images, a.image_size)
        info += f"  images={len(urls)} from {a.images} size={a.image_size or 'as stored'}"
    wp = []
    if not a.no_warmup:  # same shapes, other prompts (no prefix-cache hits on the measured set)
        wp, wo = B.make_workload(a, a.vocab, a.seed + 1000)
        if a.images:  # the last images of the folder (the measured run starts at the first)
            wp = [(urls[-1 - i % len(urls)], QUESTIONS[i % len(QUESTIONS)]) for i in range(len(wp))]
        n = min(len(wp), max(2 * a.max_running, 64))
        wp = wp[:n]
        run(client.run(wp, [min(8, m) for m in wo[:n]], a.temperature, [0.0] * n))
        if client.errors:
            raise SystemExit(f"warm-up failed: {client.errors[0]}")
    prompts, out_lens = B.make_workload(a, a.vocab, a.seed)
    if a.images:
        prompts = [(urls[i % len(urls)], QUESTIONS[i % len(QUESTIONS)]) for i in range(len(prompts))]
    arrivals = B.poisson_arrivals(len(prompts), a.request_rate, a.seed) if a.mode == "online" else [0.0] * len(prompts)
    client.connect.clear()
    client.sent = 0.0
    before = server_counters(a)
    dt, times = run(client.run(prompts, out_lens, a.temperature, arrivals))
    after = server_counters(a)
    if client.errors:
        raise SystemExit(f"{len(client.errors)} requests failed, the first: {client.errors[0]}")
    got = [len(ts) for ts in times]
    assert B.lengths_ok(got, out_lens, a.stop_ids), (got[:8], out_lens[:8])
    n_in, n_out = (0 if a.images else sum(len(x) for x in prompts)), sum(got)
    row = dict(engine=a.engine, transport="http", model=a.model, mode=a.mode, tag=a.tag, max_running=a.max_running,
               temperature=a.temperature, num_requests=len(prompts), input_tokens=n_in, output_tokens=n_out,
               seconds=round(dt, 3), output_tok_s=n_out / dt, total_tok_s=(n_in + n_out) / dt, req_s=len(prompts) / dt)
    if a.stop_ids is not None:
        row.update(eos_stopped=sum(m < n for m, n in zip(got, out_lens)), stop_token_ids=list(a.stop_ids))
    if a.prompts_file:
        lens = sorted(len(x) for x in prompts)
        row.update(prompts_file=os.path.basename(a.prompts_file), input_len_p50=lens[len(lens) // 2],
                   input_len_max=lens[-1], **B.overlap(wp, prompts))
    if a.mode == "prefix":
        row.update(prefix_len=a.prefix_len, suffix_len=a.suffix_len, group_size=a.group_size, num_groups=a.num_groups)
    else:
        row.update(input_len=a.input_len, output_len=a.output_len, range_ratio=a.range_ratio)
    if a.images:
        row.update(images=os.path.basename(a.images.rstrip("/")), image_size=a.image_size)
    # latencies in every mode: offline, a request's "arrival" is the start of the run
    row.update(B.latency_stats(arrivals, times))
    # a connection that waited for a SYN retransmission (the server's listen queue was full) took a second or more
    conn = sorted(client.connect)
    row.update(connect_p50_ms=1000 * conn[len(conn) // 2], connect_max_ms=1000 * conn[-1],
               connect_slow=sum(c > 0.5 for c in conn))
    if a.mode == "online":
        row["request_rate"] = a.request_rate
    firsts = sorted(ts[0] for ts in times if ts)
    row.update(sent_ms=1000 * client.sent, first_token_ms=1000 * firsts[0],
               wave_filled_ms=1000 * firsts[min(len(firsts), a.max_running) - 1])  # the bound's worth of streams started
    if before is not None and after is not None:  # SimpleLoop's own counters over the measured run
        d = lambda k: after.get(k, 0) - before.get(k, 0)  # noqa: E731
        per = lambda total, n: 1000 * total / n if n else 0.0  # noqa: E731
        row.update(cached_tokens_total=after["cached_tokens"], retractions=after["retractions"], steps_total=after["steps"],
                   steps=d("steps"), busy_seconds=d("busy_seconds"), step_ms=per(d("busy_seconds"), d("steps")),
                   cached_tokens=d("cached_tokens"), burst_requests=d("burst_requests"),
                   engine_cpu_seconds=d("engine_cpu_seconds"), front_cpu_seconds=d("http_front_cpu_seconds"),
                   gc_seconds=d("gc_seconds") + d("http_front_gc_seconds"),
                   intake_ms=per(d("intake_delay_seconds"), d("requests")),
                   pipe_ms=per(d("pipe_delay_seconds"), d("pipe_messages")),
                   to_loop_ms=per(d("http_front_handover_seconds"), d("http_front_steps")))
    print(f"== {a.engine} over HTTP  {a.model}  mode={a.mode} {a.tag}  {info}", flush=True)
    keys = ["num_requests", "seconds", "output_tok_s", "total_tok_s", "req_s", "retractions", "ttft_p50_ms", "ttft_p99_ms",
            "itl_p50_ms", "itl_p99_ms", "e2e_p50_ms", "connect_max_ms", "connect_slow", "sent_ms", "first_token_ms",
            "wave_filled_ms", "steps", "step_ms", "busy_seconds", "cached_tokens", "intake_ms", "pipe_ms", "to_loop_ms",
            "gc_seconds"]
    if a.prompts_file or a.stop_ids is not None:
        keys += ["input_tokens", "output_tokens", "eos_stopped", "warmup_overlap", "duplicate_prompts"]
    print("  RESULT " + "  ".join(f"{k}={row[k]:.1f}" if isinstance(row[k], float) else f"{k}={row[k]}"
                                  for k in keys if k in row), flush=True)
    if a.timeline > 0:  # where the run loses time: a hole, a slow start, a tail
        bins = [0] * (int(dt / a.timeline) + 1)
        for ts in times:
            for t in ts:
                bins[min(int(t / a.timeline), len(bins) - 1)] += 1
        print(f"  TIMELINE tokens per {a.timeline:g}s: " + " ".join(str(b) for b in bins), flush=True)
    suite = dict(SUITE, track="multimodal") if a.images else SUITE
    schema.append(a.json_out, schema.stamp(row, **suite, settings=a))


if __name__ == "__main__":
    main()
