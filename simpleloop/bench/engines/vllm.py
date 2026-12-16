"""vLLM's adapters (a reference point: same token prompts and lengths, the checkpoint's default depth,
``trust_remote_code=False``). vLLM is imported inside the adapters only."""

from __future__ import annotations

import asyncio
import time

from ..workloads import PLACEHOLDER, drop_placeholders, lengths_ok


class Throughput:
    name = "vllm"

    def __init__(self, a):
        from vllm import LLM

        kw = dict(model=a.model, dtype=a.dtype, seed=0, enable_prefix_caching=False,
                  gpu_memory_utilization=0.85, max_model_len=a.input_len + a.output_len + 16,
                  max_num_seqs=max(a.batch_sizes), trust_remote_code=False,
                  skip_tokenizer_init=not a.vllm_load_tokenizer)
        if a.vllm_eager:
            kw["enforce_eager"] = True
        if a.vllm_text_only:  # multimodal checkpoints: no image budget
            kw["limit_mm_per_prompt"] = {"image": 0}
        if a.tp_size > 1:
            kw["tensor_parallel_size"] = a.tp_size
        self.llm = LLM(**kw)
        self.vocab = self.llm.llm_engine.model_config.get_vocab_size()
        self.info = f"vllm eager={a.vllm_eager} tp={a.tp_size}"

    def run(self, prompts, out_len):
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        sp = SamplingParams(max_tokens=out_len, min_tokens=out_len, temperature=0.0, ignore_eos=True)
        t = time.perf_counter()
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], sp, use_tqdm=False)
        dt = time.perf_counter() - t
        assert all(len(o.outputs[0].token_ids) == out_len for o in outs)
        return dt


class Serving:
    name = "vllm"

    def _engine_kw(self, a):
        kw = dict(model=a.model, dtype=a.dtype, seed=0, enable_prefix_caching=a.mode == "prefix",
                  gpu_memory_utilization=a.mem_fraction, max_model_len=a.max_model_len, max_num_seqs=a.max_running,
                  trust_remote_code=False, skip_tokenizer_init=not a.vllm_load_tokenizer)
        if a.vllm_text_only:
            kw["limit_mm_per_prompt"] = {"image": 0}
        if a.tp_size > 1:
            kw["tensor_parallel_size"] = a.tp_size
        return kw

    def __init__(self, a):
        self.a = a
        if a.mode == "online":
            return  # the async engine is built inside the event loop
        from vllm import LLM

        self.llm = LLM(**self._engine_kw(a))
        self.vocab = self.llm.llm_engine.model_config.get_vocab_size()
        cc = self.llm.llm_engine.vllm_config.cache_config
        self.kv_tokens = (cc.num_gpu_blocks or 0) * cc.block_size or None
        self.info = f"vllm kv_tokens={self.kv_tokens}"

    def _sp(self, n, temperature, delta=False):
        from vllm import SamplingParams

        kw = dict(max_tokens=n, min_tokens=n, temperature=temperature, ignore_eos=True)
        if self.a.stop_ids is not None:  # --stop-at-eos
            kw = dict(max_tokens=n, temperature=temperature, ignore_eos=False, stop_token_ids=list(self.a.stop_ids))
        if delta:
            from vllm.sampling_params import RequestOutputKind

            kw["output_kind"] = RequestOutputKind.DELTA
        return SamplingParams(**kw)

    def offline(self, prompts, out_lens, temperature):
        from vllm.inputs import TokensPrompt

        sps = [self._sp(n, temperature) for n in out_lens]
        t = time.perf_counter()
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], sps, use_tqdm=False)
        dt = time.perf_counter() - t
        got = [len(o.outputs[0].token_ids) for o in outs]
        assert lengths_ok(got, out_lens, self.a.stop_ids)
        cached = sum(o.num_cached_tokens or 0 for o in outs)
        return dt, dict(cached_tokens=cached, out_tokens=got)

    def online_run(self, warm, main):
        """Build the async engine, run the warm-up and the measured workload in one loop."""
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        async def go():
            engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**self._engine_kw(self.a)))
            self.vocab = engine.model_config.get_vocab_size()
            try:
                res = []
                for wl in (warm(self.vocab), main(self.vocab)):
                    res.append(await self._online(engine, *wl))
                return res
            finally:
                engine.shutdown()

        return asyncio.run(go())

    async def _online(self, engine, prompts, out_lens, temperature, arrivals):
        loop = asyncio.get_running_loop()
        times = [[] for _ in prompts]
        base = loop.time()
        t0 = time.perf_counter()

        async def one(i):
            await asyncio.sleep(max(0.0, base + arrivals[i] - loop.time()))
            async for out in engine.generate({"prompt_token_ids": prompts[i]}, self._sp(out_lens[i], temperature, True),
                                             request_id=f"r{i}-{base}"):
                now = time.perf_counter() - t0
                times[i].extend([now] * len(out.outputs[0].token_ids))

        await asyncio.gather(*(one(i) for i in range(len(prompts))))
        dt = time.perf_counter() - t0
        assert lengths_ok([len(ts) for ts in times], out_lens, self.a.stop_ids), [len(ts) for ts in times][:8]
        return dt, times


class Images:
    """Fixed batches of image prompts: the same token prompts and pixels as ours (PIL images; vLLM's processor
    cache off, so no image is served from a cache)."""

    name = "vllm"

    def __init__(self, a):
        from vllm import LLM

        self.llm = LLM(model=a.model, dtype="bfloat16", seed=0, enable_prefix_caching=False, gpu_memory_utilization=0.85,
                       max_model_len=a.max_model_len, max_num_seqs=max(max(a.batch_sizes), 8), trust_remote_code=False,
                       limit_mm_per_prompt={"image": 1}, mm_processor_cache_gb=0)
        self.info = "vllm"

    def run(self, ids, images, out_len):
        from PIL import Image
        from vllm import SamplingParams

        sp = SamplingParams(max_tokens=out_len, min_tokens=out_len, temperature=0.0, ignore_eos=True)
        # vLLM's renderer writes the marker alone; its processor adds the placeholders
        reqs = [{"prompt_token_ids": drop_placeholders(p), "multi_modal_data": {"image": Image.fromarray(im)}}
                for p, im in zip(ids, images)]
        t = time.perf_counter()
        outs = self.llm.generate(reqs, sp, use_tqdm=False)
        dt = time.perf_counter() - t
        assert all(len(o.outputs[0].token_ids) == out_len for o in outs)
        return dt, [len(o.prompt_token_ids) for o in outs]


class Accuracy:
    """The accuracy tasks' view of vLLM: ``generate`` with the same interface as ``Engine.generate`` (text
    prompts tokenized with the checkpoint's tokenizer, ``simpleloop.utils.tokenizer``), ``generate_ids`` with
    images, and log-likelihoods from prompt log-probabilities. The checkpoint's default depth only."""

    name = "vllm"
    default_depth = None
    placeholder = PLACEHOLDER  # the image placeholder token its renderer leaves out

    def __init__(self, model: str, max_running: int = 256, max_model_len: int = 4096, max_images: int = 0,
                 mem_fraction: float = 0.85, stop_ids=None, **_):
        from vllm import LLM

        from ...utils.tokenizer import load_tokenizer

        kw = dict(model=model, dtype="bfloat16", seed=0, enable_prefix_caching=False, gpu_memory_utilization=mem_fraction,
                  max_model_len=max_model_len, max_num_seqs=max_running, trust_remote_code=False)
        if max_images:
            kw.update(limit_mm_per_prompt={"image": max_images}, mm_processor_cache_gb=0)
        self.llm = LLM(**kw)
        self.tokenizer = load_tokenizer(model)
        self.stop_ids = list(stop_ids or [])
        self.scorer = _Loglik(self)
        self.info = f"vllm max_model_len={max_model_len}"

    def _sp(self, p: dict, **extra):
        from vllm import SamplingParams

        kw = dict(max_tokens=p.get("max_new_tokens", 128), temperature=p.get("temperature", 0.0), seed=0)
        if p.get("ignore_eos"):
            kw["ignore_eos"] = True
        elif self.stop_ids:
            kw["stop_token_ids"] = self.stop_ids
        kw.update(extra)
        return SamplingParams(**kw)

    def generate(self, prompts, sampling_params):
        ids = [self.tokenizer.encode(p) for p in prompts]
        sps = sampling_params if isinstance(sampling_params, list) else [sampling_params] * len(ids)
        outs = self.generate_ids(ids, sps)
        return [{"text": self.tokenizer.decode(o), "output_ids": o, "meta_info": {"completion_tokens": len(o)}}
                for o in outs]

    def generate_ids(self, ids, sampling_params, images=None):
        from vllm.inputs import TokensPrompt

        reqs = []
        for i, p in enumerate(ids):
            if images is not None and images[i]:
                import io

                from PIL import Image

                pics = [Image.open(io.BytesIO(b)) for b in images[i]]
                reqs.append({"prompt_token_ids": drop_placeholders(p, self.placeholder),
                             "multi_modal_data": {"image": pics[0] if len(pics) == 1 else pics}})
            else:
                reqs.append(TokensPrompt(prompt_token_ids=list(p)))
        outs = self.llm.generate(reqs, [self._sp(sp) for sp in sampling_params], use_tqdm=False)
        self.last_prompt_lens = [len(o.prompt_token_ids) for o in outs]  # (each image's tokens included)
        return [list(o.outputs[0].token_ids) for o in outs]

    def prompt_logprobs(self, seqs: list[list[int]], start: list[int]) -> list[list[float]]:
        """log p(seq[j] | seq[:j]) for j >= start, per sequence."""
        from vllm.inputs import TokensPrompt

        outs = self.llm.generate([TokensPrompt(prompt_token_ids=s) for s in seqs],
                                 self._sp({"max_new_tokens": 1}, prompt_logprobs=0), use_tqdm=False)
        res = []
        for s, k, o in zip(seqs, start, outs):
            lp = o.prompt_logprobs
            res.append([float(lp[j][s[j]].logprob) for j in range(max(k, 1), len(s))])
        return res


class _Loglik:
    """``Scorer``'s interface over an engine's prompt log-probabilities (vLLM, SGLang)."""

    def __init__(self, eng):
        self.eng = eng

    def continuation_logprobs(self, pairs, depth=None):
        seqs = [list(c) + list(x) for c, x in pairs]
        lps = self.eng.prompt_logprobs(seqs, [len(c) for c, _ in pairs])
        out = []
        for (c, x), lp in zip(pairs, lps):
            assert len(lp) >= len(x), (len(lp), len(x))
            out.append(float(sum(lp[-len(x):])))
        return out

    def last_logprobs(self, prompts, depth, candidates):
        pairs = [(p, [c]) for p in prompts for c in candidates]
        flat = self.continuation_logprobs(pairs, depth)
        k = len(candidates)
        return [flat[i * k:(i + 1) * k] for i in range(len(prompts))]
