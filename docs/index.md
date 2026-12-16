<h1 class="sl-logo">
  <img alt="SimpleLoop" src="assets/logo-light.svg#only-light">
  <img alt="SimpleLoop" src="assets/logo-dark.svg#only-dark">
</h1>

**SimpleLoop** is a training and inference framework for **looped LLMs**: models that run one block of layers several times for every token, also called recurrent-depth models. Its serving core follows SGLang (Engine → Scheduler → ModelRunner → Model → attention backend → KV pool). The difference is that depth belongs to the framework itself: the scheduler, the KV cache, the prefix cache, the CUDA graphs and the outputs all know how many loops each request runs.

<video controls preload="metadata" playsinline poster="assets/promo/poster-en-plain.jpg" style="width: 100%; border-radius: 8px">
  <source src="assets/promo/simpleloop-promo-en.mp4" type="video/mp4">
  <a href="assets/promo/simpleloop-promo-en.mp4">Watch the introduction video</a>
</video>

*SimpleLoop in 79 seconds (no audio). [中文版](assets/promo/simpleloop-promo-zh.mp4)*

## Why a dedicated engine

A looped model does the FLOPs of an R × L-layer model with the parameters of an L-layer one. Every per-visit cost (kernel launches, weight reads, KV writes) is paid R times per token while the weights are shared. A checkpoint trained for variable depth can also run a different depth for each request.

General-purpose engines run such a model by unrolling the loop into a deeper stack, with a virtual layer id `loop × L + layer`. That fixes the depth when the model loads and hides the loop from the scheduler, the cache and the training stack. [What depth multiplies](design/loop_costs.md) lists the costs that grow with depth and what SimpleLoop does about each.

## Highlights

- **Depth per request.** Each checkpoint declares the depth range it was trained for, and every request picks its depth within that range. Requests of different depths share a batch without gathers or scatters, and every output records the depth that produced it.
- **KV policies as data.** One object maps every (layer, loop) visit to a KV slot. A model can keep a slot per loop, share one slot across loops, or pair a global first loop with local windows. Per-token state slots keep short-convolution history next to the KV.
- **SGLang's serving core.**
    - continuous batching and overlap scheduling;
    - chunked prefill and paged KV;
    - a radix prefix cache namespaced by depth;
    - retraction under memory pressure;
    - speculative decoding: n-gram drafts, and LFlash for Ouro-2.6B (a learned block drafter with hierarchical verification), both lossless with per-loop KV (n-gram under `last_loop` is not: see [Speculative decoding](user_guide/speculative_decoding.md)).
- **Fast paths on H200 and B200.**
    - FlashInfer and trtllm-gen attention;
    - fused kernels chained with programmatic dependent launch;
    - whole-step decode CUDA graphs (also for batches that mix depths, and past 131,072 tokens of context), prefill graphs, mixed prefill + decode graphs (by default: every model on H200, Inkling 2 Mini on B200) and, for Ouro, speculative-verification graphs;
    - Inkling 2 Mini runs a layer visit in about 25 kernel launches instead of about 266.
- **The precision the checkpoint declares.** Inkling 2 Mini's NVFP4 / MXFP8 experts run with the quantized activations its checkpoint requires. On B200 they use block-scaled tensor cores; on H200 they run as exact fp16 products, from the checkpoint's 4-bit codes (NVFP4) and a lossless one-byte encoding (MXFP8).
- **One model definition for training and inference.** A model file describes only the loop program and depends on nothing inference-specific. The trainer runs these model files with gradients on: continued training with FSDP2 and elastic depth, and a retrofit of a dense Qwen3, Qwen3-MoE, Qwen2 / Qwen2.5, Llama or Mistral checkpoint into a gated shallow loop; a trained checkpoint is served as it is ([Training](user_guide/training.md)).

## Status

Version 0 is a single-process engine: `Engine.generate` in process, and an OpenAI-compatible [HTTP server](user_guide/http_server.md) around the same scheduler. Looped models from six vendors are validated with real weights: five on H200 and B200, five newer checkpoints on B200 ([Supported models](user_guide/supported_models.md)). Several GPUs of one node serve one model with a layer split or tensor parallelism, in the same process ([Multiple GPUs](user_guide/multi_gpu.md)). There is no tensor parallelism across processes or nodes, and no RL post-training yet ([Feature status](user_guide/feature_status.md)).

Measured against vLLM and SGLang on the same node (2026-12-03; long context and mixed depths 2026-12-09):

- At high concurrency (256 running requests), offline throughput is at 1.04–1.37× of the strongest baseline for every model on both GPUs, with fixed lengths, variable lengths and real text; shared prompts run 1.08–2.14× as fast. Online, every latency cell is ahead or level on both GPUs (Nanbeige's TTFT p99 with variable lengths on H200 was ahead in all four round-18 runs).
- At fixed batches the four dense models are ahead of vLLM / SGLang in every decode and prefill cell on both GPUs (1.01× or more since round 15; batch-1 decode 1.05–1.45×).
- Inkling 2 Mini decodes 1.09–1.45× as fast as vLLM nightly on both GPUs, from batch 1 to 256, and prefills 1.05–1.59× as fast.
- Inkling 2 Mini with images (one photo per request), and its chat traffic, lead vLLM nightly online in every latency column on B200 (images at 4–32 requests/s, chat at 16–32); on H200, chat at 16 requests/s led in every column measured in a later run on one node with both servers warm.
- On two, four and eight B200s, IQuest-40B with tensor parallelism decodes at 1.07–1.37× (batch 1 to 256) and prefills at 1.03–1.12× of vLLM with the same parallelism; online at 2 requests/s on two GPUs it is ahead of vLLM and SGLang in every cell (round 14).
- With long prompts on B200, Inkling 2 Mini serves its 1M-token context and gives its first token 1.16–1.38× as fast as vLLM nightly from 8k to 1M tokens; its inter-token gap is 1.09–1.30× as fast from 8k to 1M (rounds 13–15), and online long prompts get their first token 1.41× as fast (round 15); Dory leads vLLM, Nanbeige leads SGLang (1.01–1.13×), and IQuest-40B offline runs at 1.03× of vLLM (round 12). Inkling's offline long prompts are at 1.06–1.07× (rounds 14–15; 0.95× in round 8).
- The newer checkpoints on B200 (2026-12-14): Inkling 2 Mini Base 1.13–1.34× and TML-d24-varloop-research 1.08–1.37× of vLLM nightly at fixed batches; Nanbeige4.3 ahead of SGLang in every cell but one (online TTFT p99 with fixed lengths, 0.99×); IQuest Thinking offline at 1.09× of vLLM and 1.41× of SGLang (long offline prompts 0.99× of vLLM); Inkling 2 Mini ahead of SGLang main in every cell ([Newer checkpoints](performance/benchmarks.md#newer-checkpoints-b200)).
- Decode batches whose requests run different depths (Ouro, Dory) replay CUDA graphs and take 0.7–0.98× the time of the same requests all at the deepest depth; the first requests of another depth no longer wait for graph captures.
- `python -m simpleloop.profile` profiles the machine and finds its best settings per model and goal through the engine ([Profiling and automatic settings](user_guide/profiling.md)).
- LFlash speculative decoding runs Ouro-2.6B at 7.2–8.0× plain decoding's throughput for one request on GSM8K, and at 2.5–2.8× with 32 concurrent requests on the paper's seven-set mix.

Full numbers: [Benchmarks](performance/benchmarks.md).

## Getting started

- [Installation](getting_started/installation.md)
- [Quickstart](getting_started/quickstart.md)
- [Server arguments](reference/server_args.md) and [sampling parameters](reference/sampling_params.md)
