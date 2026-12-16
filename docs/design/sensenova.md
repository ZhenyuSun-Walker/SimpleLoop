# SenseNova-Loop-9B

SenseTime's SenseNova-Loop-9B is a Qwen3.5-9B text backbone whose layers 4–27 run twice, with two-stream mHC inside the loop. The engine serves its text path (`models/sensenova_loop.py`); the vision tower and the MTP layer are not loaded yet.

## The model

- 32 layers, hidden size 4096. Every fourth layer is gated full attention: 16 query heads over 4 KV heads of 256, zero-centred q / k norms, rope on the first 64 dimensions (yarn ×2 over 262,144 positions, attention factor 1 + 0.1 ln 2), and the output multiplied by sigmoid of a per-head gate that `q_proj` produces beside the query. The other 24 layers are Gated DeltaNet linear attention (16 key heads and 32 value heads of 128, a causal conv of width 4, a float32 recurrent state per value head).
- Execution plan: layers 0–3 once, layers 4–27 twice, layers 28–31 once, so 56 layer visits per token. 14 visits are full attention (KV of 56 KiB per token) and 42 are Gated DeltaNet, each with its own state.
- mHC: each pass widens its input into two equal residual streams at layer 4 and passes on their mean after layer 27. Before each sublayer a float32 router reads the RMS-normalised streams. Two read weights (sigmoid) give the sublayer's input, two write weights (2 × sigmoid) scale its output into each stream, and a 2 × 2 mixing matrix (Sinkhorn, 20 iterations in log space) mixes the streams.

The reference is the checkpoint's `modeling_sensenova_loop.py` over HF transformers' native `qwen3_5` classes. The engine never runs it; it served as an offline reference in a separate process. The tests use an oracle built from HF's native `qwen3_5` decoder layers, with the loop plan and mHC written from the vendor's description.

## Gated DeltaNet state in state rows

The engine keeps per-visit state that is not KV in **state rows** ([KV cache and memory](../user_guide/kv_cache.md#state-slots)). A Gated DeltaNet visit has two state slots in one window-2 family:

| Slot | Contents | Size per row |
|---|---|---|
| `conv` | the conv inputs of the last 3 positions (model dtype) | 48 KiB |
| `rec` | the recurrent state, 32 × 128 × 128 float32 (`StateSlotSpec.dtype`) | 2 MiB |

The row of position p holds the layer's state after token p. A token reads the row before it and writes its own, so the update is out of place: it moves the same bytes as an in-place update and needs no rollback.

A row of all 42 visits is 86 MiB, too large to keep for every token. The model sets `sparse_state_rows_only`, which selects a state-row rule with no checkpoints that applies to every extend forward (`mem_cache/state_rows.py`, `StateCheckpoints.always`). Each forward writes rows only at each request's last two positions. A decode step reads the row of the previous token and writes one row. The prefix cache's usual rule then resumes a request only where an earlier forward of a request ended: a finished request's end (a follow-up turn) or a chunk boundary of a long prompt. A prompt that shares only the middle of an earlier prompt recomputes from the start.

## Kernels

`kernels/gdn_triton.py` and `kernels/mhc_triton.py`, Triton with pointer loads and no atomics, so every launch is deterministic. All per-request quantities come from per-token device tensors: positions, the token's request row, its index within its request in the forward (`ForwardBatch.extend_offsets`), and its output row. So decode, prefill and mixed graphs replay them (the engine's chunk graphs, for several prompts in one forward, need an attention backend that has them; FlashInfer does not, so such forwards run eagerly).

| Kernel | What it does |
|---|---|
| conv | causal conv + SiLU over q / k / v, reading lags before the request's first token from the previous row's window; writes the windows of kept rows |
| chunked rule (extends) | chunks of 64 from each request's first token in the forward, three kernels. **prep** (chunk, head): cumulative decay, A = strictly lower (β k kᵀ decay), (I + A)⁻¹, w and u. The inverse goes by 16-row blocks: forward substitution on the four diagonal blocks at once (15 rounds), then (I − M)(I + M²) D⁻¹ with M = D⁻¹N, which is exact because M⁴ = 0. **state** (request, head, value block): the state at each chunk start and v_new, sequentially over the request's chunks. **output** (chunk, head, value block): outputs, and the state after every kept token, computed from its chunk's start state so that states do not depend on chunk boundaries |
| recurrent rule (decode) | the gated delta rule token by token, one program per (request, value head, value block); 5.4–6 TB/s of state at 64–256 requests on B200 |
| gated norm | RMSNorm of each head's output times silu(z) |
| mHC route | the router's logits, read / write weights, Sinkhorn, the branch and the sublayer's input norm. One program per token; batches of up to 64 tokens (decode steps) split the logits over 16 programs per token, and a second launch adds the partial sums in a fixed order and does the rest (B200: 8.3 against 11.6 µs at one token) |
| mHC merge | mix · R + post × output |

Precision:

- q and k are L2-normalised in float32, as fla and HF transformers 5.24 do. The state and every intermediate of the chunked form stay float32; fla keeps w, u, h and v_new in bf16.
- q kᵀ and k kᵀ are computed from the raw bf16 q and k, whose products are exact in the float32 sum, and scaled by the norms afterwards.
- The chunked form's other matrix products run in TF32×3 (about float32) by default. `SIMPLELOOP_GDN_TF32=1` runs them as one TF32 product for bf16 / fp16 models, an approximation and so off by default; end to end it is up to 10% faster (batch 256; see Speed). In a micro-benchmark, TF32 moves w and u by up to 8e-4 and states by 1.4e-3 of their largest values. On the real checkpoint, the engine's mean KL from the fp32 reference is 3.6e-3 with TF32 and 2.8e-3 with TF32×3, and the bf16 reference's own is 4.0e-3.
- The mHC kernels keep the reference's rounding points.

Time on one B200, per Gated DeltaNet visit for 8 requests of 1024 tokens:

| Kernel | First version (TF32×3, forward substitution row by row) | Now, with `SIMPLELOOP_GDN_TF32=1` (TF32) |
|---|---|---|
| prep | 2513 µs (forward substitution row by row as reductions) | 662 µs |
| state | 1178 µs | 447 µs |
| output | 1225 µs | 456 µs |

A whole prefill forward of 8 × 1024 tokens takes 275 ms with TF32, against 398 ms with the first kernels. GEMMs take 118 ms of it and the Gated DeltaNet kernels 86 ms. The mHC router, at one program per token, takes 28 ms; it is the next candidate, by blocking tokens so that each router chunk is read once per block.

flash-linear-attention's kernels do not run on Triton 3.9, which removed block pointers. FlashInfer's Gated DeltaNet prefill returns only final states (plus checkpoints every 64 tokens) and sizes its grid from host-side sequence lengths, so it fits neither the last-two-positions rule nor padded graphs.

## Speed

One B200, bf16, CUDA graphs, `scripts/bench_serving.py` (1024 prompt tokens and 256 output tokens unless noted), the default TF32×3 and `SIMPLELOOP_GDN_TF32=1` in the same job (2026-12-14):

| Cell | Output tokens/s, default (TF32×3) | With `SIMPLELOOP_GDN_TF32=1` | Notes (default; TF32 in brackets) |
|---|---|---|---|
| batch 1 | 151 | 152 | 6.6 ms per token |
| batch 16 | 1,616 | 1,676 | |
| 1024 prompts, up to 256 running | 4,331 | 4,769 | 21,653 tokens/s in all; prefill takes 38 of 61 s (33 of 55 s) |
| 1024 chat prompts (Dolly instructions, about 90 tokens), stop at EOS, up to 512 out | 10,571 | 10,729 | |
| online, 8 requests/s, 256 prompts | 1,830 | 1,831 | TTFT p50 52 / p99 152 ms (45 / 118), ITL p50 8.5 / p99 53 ms (8.3 / 46) |

With up to 256 running requests the pool holds KV for 1.03 M tokens (56 KiB each: 14 full-attention visits) and 977 Gated DeltaNet rows (86 MiB each, 82 GiB). A request holds two rows while it decodes. Neither vLLM nor SGLang serves the model yet (their pull requests are unmerged), so there is no baseline engine to compare against.

## Not yet

Image and video inputs (the 27-block ViT), the MTP layer (speculative decoding), tensor parallelism and layer splits.
