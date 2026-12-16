# Quickstart

`Engine` holds the model, tokenizer, scheduler and KV pool in one process, and `generate` runs a set of requests to completion with continuous batching. The same engine [serves over HTTP](#serve-over-http).

## Generate text

```python
from simpleloop import Engine

# max_loops sizes the per-loop KV slots; requests may then run any trained depth up to it
engine = Engine(model_path="nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16", max_loops=4)

out = engine.generate("The capital of France is", {"max_new_tokens": 16, "temperature": 0.0})
print(out["text"])
print(out["meta_info"]["loop_schedule"])   # the depth and KV policy that produced the tokens
```

A single prompt returns one result dict (a list of `n` dicts when `n` > 1). A list of prompts returns a list.

## Choose the depth per request

Dory was trained with 1 to 4 loops, so each request can pick its own depth. Requests of different depths run in the same batch.

```python
prompts = [
    "Prove that the square root of 2 is irrational.",
    "Translate 'good morning' into French.",
]
params = [
    {"max_new_tokens": 256, "temperature": 0.0, "num_loops": 4},
    {"max_new_tokens": 16, "temperature": 0.0, "num_loops": 1},
]
for out in engine.generate(prompts, params):
    print(out["meta_info"]["loop_schedule"]["num_loops"], out["text"])
```

A depth outside the checkpoint's trained range, or deeper than the engine's `max_loops`, is refused. See [Loop depth](../user_guide/loop_depth.md).

## Token ids and log-probabilities

```python
out = engine.generate(
    input_ids=[[1, 2, 3, 4], [5, 6, 7]],
    sampling_params={"max_new_tokens": 8, "temperature": 0.0, "return_logprob": True},
)
for o in out:
    print(o["output_ids"], o["meta_info"]["output_token_logprobs"])
```

## Configure the engine

`Engine` takes the fields of `ServerArgs` as keyword arguments, or a `ServerArgs` object:

```python
from simpleloop import Engine, ServerArgs

args = ServerArgs(model_path="ByteDance/Ouro-1.4B", mem_fraction_static=0.8, disable_radix_cache=True)
engine = Engine(args)
```

## Serve over HTTP

```bash
pip install -e ".[server]"
python -m simpleloop.launch_server --model-path nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 --max-loops 4
```

```bash
curl http://127.0.0.1:30000/v1/completions -H "Content-Type: application/json" -d '{
  "prompt": "The capital of France is", "max_tokens": 16, "temperature": 0, "num_loops": 2, "stream": true
}'
```

The server speaks OpenAI's chat and completions APIs, so OpenAI's clients work against `http://127.0.0.1:30000/v1`; `num_loops` goes in `extra_body`. The chat endpoint uses the checkpoint's chat template (Dory1.0's tokenizer has none: pass `--chat-template FILE`, or use completions as above). Every `ServerArgs` field is a flag of the launcher. See [HTTP server](../user_guide/http_server.md).

## Next steps

- [Server arguments](../reference/server_args.md), [sampling parameters](../reference/sampling_params.md), and the [result format](../reference/engine.md)
- [HTTP server](../user_guide/http_server.md): endpoints, request fields, streaming, cancellation
- [Supported models](../user_guide/supported_models.md)
- [CUDA graphs and scheduling](../user_guide/cuda_graphs.md): what runs fast and what still runs eagerly
