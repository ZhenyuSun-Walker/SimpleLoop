# Loop depth

A request's depth (`num_loops`) is the number of times the model's looped block runs for each of its tokens. SimpleLoop treats depth as a property of the request, not of the loaded model.

## What a checkpoint declares

Every model class reads a `LoopSpec` (`simpleloop/loop/spec.py`) from the checkpoint's config:

| Field | Meaning |
|---|---|
| `default_loops` | the depth used when neither the server nor the request sets one |
| `min_loops`, `max_loops` | the depth range the checkpoint was trained or validated with |
| `kv_policies` | the KV policies it supports; the first is the default ([KV cache and memory](kv_cache.md)) |
| `has_exit_gate` | whether it has an exit gate (Ouro) |

| Model | Default depth (config field) | Trained range | KV policies |
|---|---|---|---|
| Ouro | `total_ut_steps` (4 for Ouro-1.4B) | 1 to the default | `per_loop`, then `last_loop` (the paper's lossy decode-time sharing, [KV cache and memory](kv_cache.md#ouro-with-last_loop)) |
| Dory | `n_recurrent_loops` (2 for Dory1.0-4B) | 1–4 | the policy it was trained with (`recurrent_kv_cache_mode`) first, then the other of `per_loop` / `last_loop` |
| Inkling 2 Mini | passes of the core (3) | fixed; the `TML-d24-varloop-research` checkpoint: 1–5 | `per_loop` |
| IQuest-Coder-Loop | `loop_num` (2) | fixed | `loop0_global+local_window` |
| Nanbeige4.2 | `num_loops` (2) | fixed | `per_loop` |
| SenseNova-Loop-9B | 2 | fixed | `per_loop` |

The engine refuses a depth outside the trained range, or a KV policy the checkpoint does not declare. A shallower depth is not a free knob: halving Ouro's depth, for example, raises harmful compliance about 5×. Running deeper than trained usually degrades quality. For research, `allow_untrained_loop_config=True` lifts the check.

## Setting the depth

| Where | Field | Effect |
|---|---|---|
| engine | `num_loops` | default depth for requests; `None` uses the checkpoint's default |
| engine | `max_loops` | the deepest any request may run; defaults to `num_loops`. It sizes the per-loop KV slots, so it costs memory even when requests run shallower |
| engine | `kv_policy` | the KV policy for every request; must be declared by the checkpoint |
| engine | `allow_untrained_loop_config` | accept depths and policies the checkpoint does not declare |
| request | `num_loops` in the sampling parameters | this request's depth, at most `max_loops` |

```python
engine = Engine(model_path="ByteDance/Ouro-1.4B")                 # default depth 4, max_loops 4
fast = engine.generate("2 + 2 =", {"num_loops": 2, "max_new_tokens": 4})
```

## Mixed-depth batches

A batch is sorted by non-increasing depth. The requests still running at loop r are therefore always a prefix of the batch, with contiguous tokens. Eagerly, `LoopRunner` runs loop r on that prefix only, so shallow requests stop early without gathers or scatters.

A decode step of such a batch replays a [depth graph](cuda_graphs.md#depth-graphs): every loop over every row, the rows of requests that have stopped masked (their state kept, their KV writes sent to a dummy slot, their attention cut to one key). On B200 and H200 a batch of depths 1–4 in equal shares then decodes in 0.7–0.98× the time of the same requests all at depth 4, and 1.5–23× faster than eagerly. Prefill forwards of several depths, and every mixed-depth batch with a layer split or tensor parallelism, run eagerly. A fresh prompt rides in a decode step ([mixed steps](kv_cache.md#chunked-prefill-and-retraction)) only beside requests of its own depth.

## Prefix caching across depths

KV written at different depths differs: the coda layers, and the shared or last-loop slots, depend on the total depth. The radix cache is therefore namespaced by `(kv_policy, num_loops)`, and only requests of the same depth reuse a cached prefix.

## The loop schedule record

Every result carries `meta_info["loop_schedule"]`: the depth and KV policy that produced its tokens. An RL learner needs this record to recompute a rollout's log-probabilities at the same depth. With per-token exit, it would become a per-token list.

## Automatic depth (`num_loops="auto"`)

With a depth head, a request can leave its depth to the engine: `num_loops="auto"` in its sampling parameters
(or `num_loops="auto"` for the engine, which makes it the default of requests that set none). The head is a
small request-level classifier trained on the frozen model (`simpleloop/loop/depth_head.py`,
[training it](training.md#a-depth-head-for-num_loopsauto)):

- its input is the looped block's output after the first pass over the prompt, pooled as the mean of the rows
  concatenated with the last row;
- it gives one continue-score per depth, `c_t = sigmoid(u_t · pool(z) + b_t)` for t = `k_min` … K−1;
- the request runs at the first depth t whose score is below the threshold `tau`, otherwise at K. A higher
  `tau` stops earlier and gives a shallower mean depth.

| Where | Field | Effect |
|---|---|---|
| checkpoint | `depth_head.*` tensors, `loop_config.depth_head` in `config.json` (`input`, `pooling`, `tau`, `k_min`, `max_loops`, optional `window`) | the head the engine loads with the model |
| engine | `depth_head` | a head file (`depth_head.safetensors`, a directory holding one, or a checkpoint exported with its head) in place of the checkpoint's |
| engine | `depth_head_tau` | the threshold in place of the head's own |
| engine / request | `num_loops="auto"` | let the head choose the depth (a request's explicit depth always wins) |

```python
engine = Engine(model_path="/models/Ouro-1.4B", depth_head="/heads/ouro-1.4b/depth_head.safetensors")
out = engine.generate("2 + 2 =", {"num_loops": "auto", "max_new_tokens": 4})
out["meta_info"]["loop_schedule"]   # {"num_loops": 3, "kv_policy": "per_loop", "auto": {"scores": [0.91, 0.62, 0.31]}}
```

**How a request runs.** Its prefill runs the prelude and the first pass over the prompt. The head then
decides, and the same forward continues with the remaining passes up to the chosen depth k\*, then the coda.
Requests decided in one forward are sorted by depth, as every mixed-depth batch is. The request then decodes at
k\* like any request of that depth, in [depth graphs](cuda_graphs.md#depth-graphs) beside fixed-depth requests.
KV of the passes beyond k\* is never written. The decision is final, and is kept when the request is retracted.

**Details:**

- *Long prompts.* The head reads the first chunk of a chunked prefill (`chunked_prefill_size` tokens). A head
  fitted by `simpleloop.train.depth_head` records the decision window of its table (`window`); serve it with
  `--chunked-prefill-size` equal to that window, or prompts longer than the shorter of the two are scored on
  other rows than in training (the engine logs a warning at start-up).
- *Prefix cache.* The cache is namespaced by depth, so a prompt whose prefix is cached at some depth is
  *probed* first: the prelude and pass 1 over its first chunk run only to decide. The request is then admitted
  at k\* and reuses the cache of that depth. The probe's rows are freed.
- *Repeated prompts.* A prompt asked again while its decision is remembered (the last 4096 decisions) takes
  that depth without a forward. So do `n > 1` samples, and other copies of a prompt, that wait for the first
  copy's prefill through the prefix cache. Copies admitted in the same forward are each scored there: copies of
  a short prompt (at most 32 tokens, more with a `page_size` above 32), which the in-batch prefix sharing does not
  hold back, and every copy with `disable_radix_cache=True`. The head reads each copy's own rows, which hold the
  same tokens: the copies got the same scores and depth in every case we checked, but each is a decision of its own.
- *What shares the forward.* The head reads only the request's own rows. Those rows come from pass 1's GEMM
  and attention kernels, which may round differently with the size of the batch, so the scores can differ in
  the last bits from one batch to another. A score within float noise of `tau` can then choose another
  depth. A remembered prompt keeps its first decision.
- *The record.* The decision and the head's scores are in the [loop schedule record](#the-loop-schedule-record)
  (`loop_schedule.auto.scores`).

**What to expect.** No checkpoint ships a head, and `"auto"` is off unless you load one. Heads trained as
described (frozen model; labels from the loss of a gold continuation) were measured on Ouro-1.4B and
Dory1.0-4B (GSM8K, ARC-Challenge, HellaSwag). At the same mean depth they did not beat a random mixture of
fixed depths, and on GSM8K and ARC they lost by 1–5 points of accuracy.

- The loss of a gold continuation barely changes past depth 2, while generation accuracy still rises, so
  such heads send math prompts shallow.
- A fixed shallower depth can be the better saving. Ouro-1.4B at depth 3 matches depth 4 on all three tasks.
- Train and check a head on your own traffic, against fixed depths, before relying on it.
- On throughput: a batch decodes at about the cost of its deepest request, so mixed depths save less than
  their mean suggests once several requests run together.

**Limits.**

- The fused prefill runs eagerly (no prefill graph or side stream), and the decode pipeline is flushed before
  it.
- A layer split, tensor parallelism and prompts with images refuse `"auto"`.
- The engine refuses at start-up a head it cannot run:
    - one on a model that does not expose its loop block's output (Inkling 2);
    - one whose input width is not twice the model's hidden size;
    - one whose `k_min` exceeds `max_loops`;
    - a checkpoint's head under `load_format="dummy"` (pass a head file with `depth_head` instead).

  A head whose deepest choice exceeds `max_loops` is capped there.
- The decision is per request. Per-token exit is not implemented (see [below](#per-token-exit)).
- Without a head, `"auto"` is refused.

## Per-token exit

Ouro's exit gate is loaded (`exit_gate_logits`) but not used for serving yet. A token that exits early never writes the KV of the deeper loops, so a fill policy for that KV has to be defined first.
