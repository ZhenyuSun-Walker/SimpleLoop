"""Is the Ouro bf16 serving error rounding noise? Compare it with bf16-vs-fp32 error per depth."""
import sys

import torch

sys.path.insert(0, "tests")
from conftest import full_logits, random_prompts, strong_engine  # noqa: E402
from test_cuda import _cfg, _oracle_error  # noqa: E402

cfg = _cfg("ouro")
prompts = random_prompts(3, 5, 30, seed=3)
fp32 = strong_engine("ouro", cfg, device="cuda", dtype="float32", attention_backend="torch_native", max_loops=3)
# (before the bf16 engines: the fused-kernel switch is process-wide, and an engine built later with the other
# setting makes this one refuse to run)
ref = {d: torch.log_softmax(full_logits(fp32, prompts[2], d).double(), -1) for d in (1, 2, 3)}
for d in (1, 2, 3):
    sp = {"max_new_tokens": 12, "temperature": 0.0, "return_logprob": True, "num_loops": d}
    row = [f"depth {d}"]
    for name, kw in [("fi graph+fused", {}), ("fi eager ref-ops", dict(disable_cuda_graph=True, disable_fused_kernels=True))]:
        e = strong_engine("ouro", cfg, device="cuda", dtype="bfloat16", max_loops=3, chunked_prefill_size=16, **kw)
        err, agree = _oracle_error(e, prompts, e.generate(input_ids=prompts, sampling_params=sp), [d] * 3)
        a = torch.log_softmax(full_logits(e, prompts[2], d).double(), -1)
        b = ref[d]
        row.append(f"{name}: serving err {err:.4f} agree {agree:.2f} | bf16-vs-fp32 {float((a - b).abs().mean()):.4f}")
    print("  ".join(row), flush=True)
