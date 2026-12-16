# Speculative decoding

## n-gram drafts

```python
engine = Engine(
    model_path="ByteDance/Ouro-1.4B",
    speculative_algorithm="ngram",
    speculative_num_draft_tokens=4,   # longest draft per step
    speculative_ngram_max_n=4,        # longest suffix to match
    speculative_ngram_min_n=1,        # shortest suffix to match
)
```

The n-gram worker drafts by prompt lookup. It finds the latest earlier occurrence of the request's current suffix, trying the longest n first, and proposes the tokens that followed it.

The scheduler then verifies every draft in one `TARGET_VERIFY` forward of the target model: an extend over `[last_token, *draft]` with logits at every position. It accepts a prefix of each draft, with greedy or sampling verification, and frees the KV of the rejected tokens. A draft token outside the model's output vocabulary (a model may embed more ids than its logits cover, as Inkling 2 Mini does, and an n-gram draft copies prompt ids) has probability 0 and is rejected. Results carry `meta_info["spec_verify_steps"]`, the rounds the request took part in (with or without a draft of its own), and `meta_info["spec_accepted_tokens"]`, the accepted draft tokens its output kept (none past a stop token).

!!! note "Status"
    n-gram verification runs eagerly: its drafts vary in length, and the extend graphs (below) serve models whose loop ranges are the whole program (Ouro). Eager decode is 2.8–4.4× slower than graph replay (Ouro and Dory on H200, batch 1 and 16), so n-gram speculation is a correctness path. Drafts are chains; tree drafts need a tree mask in `ForwardBatch` and in the attention backends.

## LFlash (Ouro-2.6B)

```python
engine = Engine(
    model_path="ByteDance/Ouro-2.6B",
    speculative_algorithm="lflash",                      # or "lflash_single"
    speculative_draft_model_path="path/to/LFlash-Ouro-2.6B",  # drafter.safetensors + metadata.json
)
```

LFlash drafts a whole block per pass with a learned drafter that shares the target's layers. The drafter keeps
Ouro's embeddings, norms, MLPs and LM head and brings its own attention projections (q / k / v / o per layer). Its
input is 16 positions, the pending token and 15 masks (the target's embedding of `mask_token_id`). Its attention reads
the target's KV of the loop the checkpoint names (`memory_loop`, the fourth for Ouro-2.6B) for every earlier position,
plus all 16 keys of the block. One pass gives 15 candidates.

- **`lflash_single`:** the scheduler verifies `[pending, 15 candidates]` in one forward at full depth (a `TARGET_VERIFY`
  step) and accepts the matching prefix plus the target's own next token.
- **`lflash`** (hierarchical verification, the paper's default): the first loop alone checks the block. If it confirms
  at least `speculative_lflash_min_match` candidates, those rows are kept, loop 1's next token becomes the next
  pending token, and another block is drafted behind them. Its memory for the kept rows is their loop-1 KV. This repeats
  while loop 1 agrees, up to `speculative_lflash_max_blocks` blocks. Loops 2-4 then run once over the whole window from
  the kept loop-1 states (`LoopRunner.run_loops`), and the final predictions decide what is accepted. With several
  requests, the window grows only while at least `speculative_lflash_min_active` of them still extend theirs.

Both modes are lossless with the `per_loop` KV policy: every token is the full-depth target's greedy choice given the
tokens before it. Where the target's top two logits tie in bf16, decode kernels and verification kernels can break the
tie differently, so an output can differ from plain decoding's from that token on.

Under `last_loop` (Dory; Ouro on request) n-gram speculation is not lossless. All loops of a layer share one KV slot,
and a verified block runs loop by loop like a prompt, so at each loop a draft token attends to the tokens before it in
the block at that same loop, where plain decoding would attend to their last loop's KV. Outputs then differ from plain
decoding's (on a small Ouro on the CPU, 10 of 12 greedy outputs did). LFlash refuses any policy but `per_loop`.

The rounds are those of the authors' reference decoder. On the same prompts both give the same tokens per round, and
on outputs that are the same tokens the same number of rounds, with single-block and with hierarchical rounds, on H200
and B200 ([Benchmarks](../performance/benchmarks.md#per-prompt-set-in-the-setting-of-the-papers-table-1)). The one
difference is the cap on blocks per window: the reference decoder has none, while `speculative_lflash_max_blocks` (16)
ends a window at 256 tokens, which binds only on outputs that repeat themselves.

The drafter's checkpoint carries its training contract (`metadata.json`): the target model and revision, the memory
loop, block size, mask token, dtype and the alignment rules. The worker refuses a checkpoint whose contract it does not
implement.

The drafter pass, the first-loop check and the deep verification all replay CUDA graphs, captured when the engine
starts (a first-use capture stalls a running batch for 0.1–0.5 s):

- the drafter: one per padded block count and attention variant (prefix length range, with or without a first-loop
  window);
- the target ("extend graphs", `CudaGraphRunner`): one per padded (slots, tokens per slot, loop range): one block
  at full depth and, for the batch sizes that run hierarchical rounds, one block in the first loop and a window in
  loops 2–4. A request takes one slot, or several when it brings more tokens than a slot holds (a prompt, below).

The drafter's attention (`kernels/lflash_triton.py`) reads the target's KV through the token-slot pool and splits the
prefix across 1, 4 or 16 programs, so a graph per split count serves every prefix length. The count follows the
prefix length and the number of blocks: a lone block is latency-bound and wants its prefix on many programs, while 16
blocks × 16 heads fill the GPU by themselves (B200, one block behind 800 keys: 4.31 / 2.97 / 2.42 ms per drafter pass
with 1 / 4 / 16 programs; 16 blocks: 5.43 / 4.91 / 5.21).

**Prompts ride in the verification forward.** A prefill is a forward of its own, about as long as a round, and no
request decodes during it (B200: 10.4 ms for one prompt as a prefill graph, against 13.8 ms for the verification of 16
requests' blocks; two prompts admitted together run eagerly and take about 60 ms). A request decoded by LFlash ends
about eleven times sooner than a plain one, so in a batch a slot frees every other round. While requests decode, a
single-block round therefore carries the prompts of the requests admitted just then in its verification forward
(`speculative_lflash_fold_prefill`, on by default):

- a prompt is cut into slots of one block's length (16 tokens) next to the drafted blocks. Every layer visit stores
  the keys of all its tokens before its attention runs, so a slot reads the slots before it as one long entry would;
- the request's first token comes out of that forward, and its first block is drafted in the next round;
- a round that would be hierarchical (a lone request under `lflash`) runs as a single-block round when it carries a
  prompt;
- chunked prompts, requests of another depth, and prompts that do not fit the verification graphs (48 slots beyond
  the running requests: 768 tokens in all) get a prefill forward as before.

GSM8K with `lflash_single`, the tree before and after on one node (C × 16 requests, two runs each): B200 2291 → 2447
tok/s at C = 4 and 4757 → 6681 at C = 16; H200 1663 → 1776 and 3266 → 4108 (these also hold the smaller kernel
changes of that day; folding alone is +7% and +40% on B200).

**Which rounds `lflash` runs.** A hierarchical window pays when few requests share the round: the extra drafter pass
and first-loop pass then serve the requests that gain from them. In a bigger batch every extension costs those passes
for the whole batch while the requests that stopped extending wait, and splitting the verification into the first
loop and the rest costs 2–4% by itself. So `lflash` runs hierarchical rounds for decode batches of at most
`speculative_lflash_hierarchy_max_batch` requests (default 1) and single-block rounds for bigger ones; as a batch's
requests finish, its last request decodes alone and gets them. For two requests, `2` gained 5–10% on GSM8K and cost
2–6% on the mix (C × 16 requests, B200 and H200); from four requests on, hierarchical rounds trailed single-block
ones on both. In a batch, a pass grows windows only when at least `speculative_lflash_min_active` (0.75) of the
round's requests would extend theirs, and a window that stops keeps its last block whole, since the deeper loops may
accept more of it than the first loop did.

For a lone request the round type is chosen by measured throughput (`speculative_lflash_adaptive`, for batches of up
to `speculative_lflash_adaptive_max_batch` requests, default 1), because what a window buys depends on the text. On
short answers the first loop confirms most blocks, and a window spans two or more per round. On long reasoning traces
few windows extend, and a hierarchical round then costs more than a single-block one. The worker keeps the tokens and
seconds of the last 32 rounds of each type, runs the faster type, and retries the other every 16 rounds.
`speculative_lflash_adaptive=False` with a large `speculative_lflash_hierarchy_max_batch` and
`speculative_lflash_min_active=0.5` runs the paper's decoder (every round hierarchical).

Measured 2026-11-30, before prompts were folded into the verification forward (current numbers: [Benchmarks](../performance/benchmarks.md#speculative-decoding-lflash-on-ouro-26b)): Ouro-2.6B in bf16, greedy, at most 2048 new tokens, C concurrent requests (C × 8 requests in
all, at least 16), output tok/s, each row from one node. The mix is the seven sets of the paper's Table 1 (GSM8K,
MATH-500, AIME25, HumanEval, MBPP, BBH, MT-Bench) in turn, one user message each through Ouro's chat template.

| GPU, prompts | C | AR | `lflash_single` | `lflash` |
|---|---|---|---|---|
| B200, GSM8K | 1 | 121 | 896 | 976 |
| B200, GSM8K | 16 | 1132 | 4523 | 4465 |
| B200, mix | 1 | 120 | 464 | 452 |
| B200, mix | 32 | 1715 | 4814 | 4810 |
| H200, GSM8K | 1 | 100 | 657 | 683 |
| H200, GSM8K | 16 | 811 | 3253 | 3245 |
| H200, mix | 1 | 98 | 335 | 350 |
| H200, mix | 32 | 1171 | 2842 | 2853 |

The sweep against plain decoding at more concurrency levels, on the merged tree: [Benchmarks](../performance/benchmarks.md#speculative-decoding-lflash-on-ouro-26b).

Tokens per round: about 11 on GSM8K and 6.4–7.1 on the mix (mostly long reasoning traces) in single-block rounds;
on GSM8K 22 when every round is hierarchical. For one request at a time on short answers,
`speculative_lflash_adaptive=False` was faster still (GSM8K: 1054 tok/s on B200, 732–734 on H200); on the mix it was
4–11% slower than single-block rounds.

## Adding an algorithm

A worker only proposes drafts. Verification, acceptance and KV reclaim belong to the scheduler.

```python
from simpleloop.speculative.base import SpecWorker, register_spec_algorithm

@register_spec_algorithm("my_draft")
class MyDraftWorker(SpecWorker):
    def propose(self, reqs):
        # one draft chain per request: at most self.max_draft_len(req) tokens, may be empty
        return [[] for _ in reqs]

    def on_verified(self, reqs, accepted):
        # optional, e.g. advance a draft model's own KV
        pass
```

Select it with `speculative_algorithm="my_draft"`. A worker has access to the target model's `ModelRunner` (`self.runner`), and depth is a per-request field of the batch, so loop-specific drafts fit the same interface:

- **Depth-draft self-speculation:** draft with the same weights at fewer loops, then verify at full depth. With per-loop KV, the draft's loop 0 … d−1 KV equals what the target writes, so it can be reused instead of recomputed.
- **EAGLE / DFlash-style heads** that read the hidden state at a chosen (layer, loop).

## Depth-draft acceptance (measured; not implemented)

`scripts/depth_draft_acceptance.py` measures how well a model at depth d drafts for itself at its target depth R:

1. Depth R generates 192 greedy tokens for each of 16 prompts (prose, code, math, Q&A).
2. One teacher-forced prefill per depth then compares depth d with depth R at every position.

The columns:

- **Top-1 agreement:** the per-token acceptance of greedy verification.
- **Σ min(p_d, p_R):** the acceptance of speculative sampling at T = 1.
- **Estimated speedup:** uses the measured batch-1 step time at each depth. It assumes a graphed verify of k + 1 tokens costs one full-depth step, and takes the best k ≤ 5.

H200, 2026-11-26:

| Model (target depth R) | Draft depth d | Top-1 agreement | Σ min(p_d, p_R) | Estimated batch-1 speedup |
|---|---|---|---|---|
| Ouro-1.4B (4) | 1 / 2 / 3 | 87.3% / 94.6% / 97.6% | 80.2% / 93.9% / 97.7% | 1.82× / 1.43× / 1.16× |
| Dory-4B (2) | 1 | 95.1% | 95.5% | 1.22× |
| Dory-4B (4) | 1 / 2 / 3 | 94.2% / 97.9% / 99.0% | 94.4% / 98.3% / 99.2% | 1.67× / 1.38× / 1.15× |
| Nanbeige4.2-3B (2; trained at depth 2 only) | 1 | 36.8% | 0.3% | 0.88× |

- Checkpoints trained for variable depth (Ouro's per-step exit loss, Dory's random depth 1–4) are good drafts of themselves; a fixed-depth checkpoint is not.
- Dory at its default depth 2 gains little. A depth-1 step still costs 68% of a depth-2 step (4.28 vs. 6.27 ms), because its non-looped layers, LM head and sampling take a fixed 2.3 ms.
- Resuming the verify at loop d from the draft's states saves d loops per round but gives up the bonus token. In this cost model it was never better than verifying at full depth.
- On sampled trajectories (T = 0.8), agreement is at most 5 points lower.
