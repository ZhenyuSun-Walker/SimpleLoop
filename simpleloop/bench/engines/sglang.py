"""SGLang's adapters (a reference point: same token prompts and lengths, the checkpoint's default depth,
``trust_remote_code=False``). SGLang is imported inside the adapters only. Its default NUMA binding kills its
scheduler at start-up on some cluster nodes: run it with ``SGLANG_AUTO_NUMA_BIND=0``."""

from __future__ import annotations

import asyncio
import json
import os
import time

from ..common import free_port
from ..workloads import lengths_ok
from .vllm import _Loglik



def _config_vocab(model: str) -> int:
    """vocab_size from config.json, or from its text_config (Inkling: a vision-language config)."""
    with open(os.path.join(model, "config.json")) as f:
        cfg = json.load(f)
    return cfg.get("vocab_size") or cfg["text_config"]["vocab_size"]


class Throughput:
    name = "sglang"

    def __init__(self, a):
        import sglang as sgl

        self.llm = sgl.Engine(model_path=a.model, dtype=a.dtype, random_seed=0, disable_radix_cache=True,
                              skip_tokenizer_init=True, mem_fraction_static=0.85,
                              max_running_requests=max(a.batch_sizes), trust_remote_code=False,
                              port=free_port(), nccl_port=free_port(),
                              **({"tp_size": a.tp_size} if a.tp_size > 1 else {}))
        self.vocab = _config_vocab(a.model)
        self.info = f"sglang tp={a.tp_size}"

    def run(self, prompts, out_len):
        sp = {"max_new_tokens": out_len, "temperature": 0.0, "ignore_eos": True}  # min_new_tokens needs a tokenizer
        t = time.perf_counter()
        outs = self.llm.generate(input_ids=prompts, sampling_params=sp)
        dt = time.perf_counter() - t
        assert all(len(o["output_ids"]) == out_len for o in outs), [len(o["output_ids"]) for o in outs]
        return dt


class Serving:
    name = "sglang"

    def __init__(self, a):
        import sglang as sgl

        kw = dict(model_path=a.model, dtype=a.dtype, random_seed=0, disable_radix_cache=a.mode != "prefix",
                  skip_tokenizer_init=True, mem_fraction_static=a.mem_fraction, max_running_requests=a.max_running,
                  trust_remote_code=False)
        if a.tp_size > 1:
            kw["tp_size"] = a.tp_size
        kw.update(port=free_port(), nccl_port=free_port())
        bs = a.cuda_graph_max_bs or a.max_running
        try:  # 0.5.23 names the decode-graph bound per phase
            self.llm = sgl.Engine(**kw, cuda_graph_max_bs_decode=bs)
        except TypeError as e:
            if "cuda_graph_max_bs_decode" not in str(e):
                raise
            self.llm = sgl.Engine(**kw, cuda_graph_max_bs=bs)
        self.vocab = _config_vocab(a.model)
        self.stop_ids = a.stop_ids
        try:
            self.kv_tokens = self.llm.get_server_info()["max_total_num_tokens"]
        except Exception:  # noqa: BLE001 - informational only
            self.kv_tokens = None
        self.info = f"sglang kv_tokens={self.kv_tokens}"

    def _sp(self, n, temperature):
        if self.stop_ids is not None:  # --stop-at-eos
            return {"max_new_tokens": n, "temperature": temperature, "ignore_eos": False,
                    "stop_token_ids": list(self.stop_ids)}
        return {"max_new_tokens": n, "temperature": temperature, "ignore_eos": True}

    def offline(self, prompts, out_lens, temperature):
        t = time.perf_counter()
        outs = self.llm.generate(input_ids=prompts, sampling_params=[self._sp(n, temperature) for n in out_lens])
        dt = time.perf_counter() - t
        got = [len(o["output_ids"]) for o in outs]
        assert lengths_ok(got, out_lens, self.stop_ids)
        cached = sum(o["meta_info"].get("cached_tokens", 0) for o in outs)
        return dt, dict(cached_tokens=cached, out_tokens=got)

    def online(self, prompts, out_lens, temperature, arrivals):
        async def go():
            loop = asyncio.get_running_loop()
            times = [[] for _ in prompts]
            base = loop.time()
            t0 = time.perf_counter()

            async def one(i):
                await asyncio.sleep(max(0.0, base + arrivals[i] - loop.time()))
                gen = await self.llm.async_generate(input_ids=prompts[i], sampling_params=self._sp(out_lens[i], temperature),
                                                    stream=True)
                async for chunk in gen:
                    now = time.perf_counter() - t0
                    n = chunk["meta_info"]["completion_tokens"]
                    if n > len(times[i]):
                        times[i].extend([now] * (n - len(times[i])))

            await asyncio.gather(*(one(i) for i in range(len(prompts))))
            return time.perf_counter() - t0, times

        # the engine's own loop: SGLang binds its tokenizer-manager tasks to the loop that
        # served the first request, so a fresh loop per run would never be answered
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        dt, times = loop.run_until_complete(go())
        assert lengths_ok([len(ts) for ts in times], out_lens, self.stop_ids), [len(ts) for ts in times][:8]
        return dt, times


class Accuracy:
    """The accuracy tasks' view of SGLang: ``generate`` with the interface of ``Engine.generate`` (token prompts
    from the checkpoint's tokenizer, outputs decoded with it) and log-likelihoods from its input-token
    log-probabilities. The checkpoint's default depth only."""

    name = "sglang"
    default_depth = None

    def __init__(self, model: str, max_running: int = 256, mem_fraction: float = 0.85, stop_ids=None, **_):
        import sglang as sgl

        from ...utils.tokenizer import load_tokenizer

        self.llm = sgl.Engine(model_path=model, dtype="bfloat16", random_seed=0, skip_tokenizer_init=True,
                              mem_fraction_static=mem_fraction, max_running_requests=max_running,
                              trust_remote_code=False, port=free_port(), nccl_port=free_port())
        self.tokenizer = load_tokenizer(model)
        self.stop_ids = list(stop_ids or [])
        self.scorer = _Loglik(self)
        self.info = "sglang"

    def _sp(self, p: dict) -> dict:
        sp = {"max_new_tokens": p.get("max_new_tokens", 128), "temperature": p.get("temperature", 0.0)}
        if p.get("ignore_eos"):
            sp["ignore_eos"] = True
        elif self.stop_ids:
            sp["stop_token_ids"] = self.stop_ids
        return sp

    def generate(self, prompts, sampling_params):
        ids = [self.tokenizer.encode(p) for p in prompts]
        sps = sampling_params if isinstance(sampling_params, list) else [sampling_params] * len(ids)
        outs = self.generate_ids(ids, sps)
        return [{"text": self.tokenizer.decode(o), "output_ids": o, "meta_info": {"completion_tokens": len(o)}}
                for o in outs]

    def generate_ids(self, ids, sampling_params, images=None):
        if images is not None and any(images):
            raise ValueError("the SGLang adapter takes no images here")
        outs = self.llm.generate(input_ids=[list(p) for p in ids], sampling_params=[self._sp(p) for p in sampling_params])
        return [list(o["output_ids"]) for o in outs]

    def prompt_logprobs(self, seqs: list[list[int]], start: list[int]) -> list[list[float]]:
        """log p(seq[j] | seq[:j]) for j >= start, per sequence (each one's ids checked against the input)."""
        outs = self.llm.generate(input_ids=[list(s) for s in seqs],
                                 sampling_params=[{"max_new_tokens": 1, "temperature": 0.0} for _ in seqs],
                                 return_logprob=True, logprob_start_len=[max(k - 1, 0) for k in start])
        res = []
        for s, k, o in zip(seqs, start, outs):
            entries = [e for e in o["meta_info"]["input_token_logprobs"] if e[0] is not None]
            tail = entries[-(len(s) - k):] if len(s) > k else []
            if [e[1] for e in tail] != s[k:]:
                raise RuntimeError("SGLang's input-token log-probabilities do not line up with the prompt")
            res.append([float(e[0]) for e in tail])
        return res
