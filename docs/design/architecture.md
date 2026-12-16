# Architecture

## Goals

- **Built for looped models.** Depth (the number of loops), the KV policy and loop scheduling are concepts of the framework. vLLM and SGLang instead unroll the loop into a deeper model.
- **Structured like SGLang.** Engine → Scheduler → ModelRunner → Model → attention backend → KV pool. The module boundaries map almost one to one onto SGLang's, so its optimizations port easily.
- **Small and extensible.** Adding a model takes one model file plus one line in the registry. Adding a speculative decoding algorithm takes one `propose()` method.
- **One model definition for training and inference.** A model file describes only the loop program and depends on nothing inference-specific, so training reuses the same definition ([Training design](training.md)).

## Layers

```
Engine.generate()                      entrypoints/engine.py
  └─ Scheduler.step()                  managers/scheduler.py
       continuous batching / chunked and interleaved prefill / radix prefix cache / retraction / speculative decoding
       └─ ModelRunner.forward(ForwardBatch)        model_executor/model_runner.py
            └─ LoopRunner.run(model, fb)           loop/runner.py      ← the framework owns the depth loop
                 embed → prelude → loop_step × R (per request) → coda
                 └─ model file (loop program)      models/*.py
                      └─ LoopAttention(layer_id, loop_idx)       layers/attention.py
                           └─ CacheLayout.slot(layer, loop) → AttentionBackend   attention/*
                                └─ LoopKVPool (one K/V buffer pair per slot)      mem_cache/memory_pool.py
```

Two declarative objects run through every layer:

| Object | What it describes | Provided by |
|---|---|---|
| `LoopSpec` (`loop/spec.py`) | the checkpoint's trained depth range `[min, max]`, its default depth, the KV policies it declares, and whether it has an exit gate | the model class's `get_loop_spec(config)` |
| `CacheLayout` (`loop/cache_layout.py`) | which KV slot each attention visit `(layer_id, loop_idx)` maps to; each slot records its head count, head_dim and sliding window | built in the model's `__init__` from the runtime's `max_loops` and `kv_policy` |

## The loop program

The contract of a model file (`models/base.py`):

```python
state  = embed(input_ids)          # LoopState: dict[str, Tensor]; the first dim is always tokens
state  = prelude(state)            # layers before the loop
for r in range(depth):             # the framework chooses the depth per request
    state = loop_step(state, r)    # injection + looped layers + per-loop norm
hidden = coda(state)               # layers after the loop + final norm
logits = compute_logits(hidden)
```

`loop_step` must not depend on whether it is the last loop: anything done only after the last loop belongs in `coda`. Nanbeige, for example, applies a norm between loops and a final norm. It is rewritten so that:

- `loop_step` outputs the unnormalized stream;
- the next loop starts with a norm;
- `coda` applies the final norm.

This way every model supports a different depth per request for free.

## LoopRunner: the framework owns depth

- **Depth-sorted batches.** Requests in a batch are sorted by non-increasing depth, so the requests still running at loop r are always a **prefix** of the batch, with contiguous tokens. Shallow requests stop early, with no gather or scatter and no wasted work.
- **One place for depth logic.** `LoopRunner` is where the following live or will live, none of which need changes to model files:
    - per-request depth;
    - the schedule record;
    - self-speculation that drafts with fewer loops;
    - reuse of a CUDA graph per loop body;
    - per-token exit.

## KV policies, memory and the prefix cache

- **KV policies.** A KV policy is a mapping from visits to slots, made explicit as `CacheLayout`. The KV pool, the prefix-cache keys and the schedule record all read it. vLLM and SGLang use a virtual layer id `loop × L + layer` instead.
- **Memory.** It follows SGLang's three levels: `ReqToTokenPool`, a token allocator, and `LoopKVPool`. One token allocation covers that token's KV for every (layer, loop) visit.
- **Prefix cache.** It is namespaced by `(kv_policy, num_loops)`, because KV written at different depths differs.

Details: [KV cache and memory](../user_guide/kv_cache.md).

## State slots

Short convolutions and similar loop state are stored per token, next to the KV: `CacheLayout` binds state slots per (layer, loop, kind). Prefix-cache hits, chunked prefill, retraction and speculative rollback are therefore correct by construction, without per-request state copies ([State slots](../user_guide/kv_cache.md#state-slots)).

## Model-specific attention

A model whose attention is not plain `softmax(qk)v` declares its own backend (`attention_backend = "rel_bias"` for Inkling 2 Mini). It also provides a PyTorch reference op for CPU and for `disable_fused_kernels=True`. The backend then owns only the per-batch index tables and the static buffers for CUDA graphs ([Inkling 2 Mini kernels](inkling_kernels.md#attention)).

## Fused kernels

On CUDA inference, a model's PyTorch reference ops are replaced by fused kernels. The kernels reproduce the reference's intermediate roundings, so the two paths differ only by float reassociation (see [Rules the kernels follow](inkling_kernels.md#rules-the-kernels-follow)). Training and CPU use the reference ops, which are plain PyTorch and support autograd.

## Weights

- **Names.** Parameter names match the HF checkpoint, so loading and saving need no conversion. QKV and gate/up are fused, with TP-sharded weight loaders.
- **Strict loading.** An extra or missing tensor is an error.
- **No checkpoint code.** Configs and weights are read as data. Code shipped with a checkpoint is never executed.
