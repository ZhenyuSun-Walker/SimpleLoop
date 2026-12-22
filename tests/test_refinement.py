"""The refinement runner is tested offline, including with LoopMap when installed."""

from types import SimpleNamespace

import pytest
import torch

from simpleloop.loop.runner import LoopRunner
from simpleloop.models.loopmap import LoopMapAdapter


class _Refiner:
    def __init__(self, stop_at=None):
        self.stop_at = stop_at
        self.calls = []

    def encode(self, inputs, num_loops):
        assert torch.is_inference_mode_enabled()
        self.calls.append("encode")
        return inputs.clone()

    def loop_step(self, state, loop_idx):
        self.calls.append(loop_idx)
        state.mul_(2).add_(1)
        return loop_idx + 1 == self.stop_at

    def decode(self, state, num_loops):
        self.calls.append("decode")
        return state.item(), num_loops


@pytest.mark.parametrize("budget, stop_at, depth", [(1, None, 1), (4, None, 4), (4, 2, 2), (2, 5, 2)])
def test_refinement(budget, stop_at, depth):
    model = _Refiner(stop_at)
    result = LoopRunner().run_refinement(model, torch.tensor(0), num_loops=budget)
    assert result == (2**depth - 1, depth)
    assert model.calls == ["encode", *range(depth), "decode"]


@pytest.mark.parametrize("budget", [0, -1, True, 1.5, "4"])
def test_invalid_budget_before_encoding(budget):
    model = _Refiner()
    with pytest.raises(ValueError, match="num_loops"):
        LoopRunner().run_refinement(model, torch.tensor(0), num_loops=budget)
    assert not model.calls


@pytest.mark.parametrize("images", [
    torch.zeros(3, 32, 32), torch.zeros(0, 3, 32, 32), torch.zeros(2, 3, 31, 32),
    torch.zeros(2, 3, 32, 32, dtype=torch.uint8),
])
def test_loopmap_invalid_images(images):
    model = SimpleNamespace(training=False, sequence_parallel_inference=None, patch_size=16)
    with pytest.raises(ValueError, match="tensor|patch size"):
        LoopRunner().run_refinement(LoopMapAdapter(model), images, num_loops=1)


def test_loopmap_matches_official_mapper():
    loopmap = pytest.importorskip("loopmap")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(123)
        model = loopmap.LoopMap(embed_dim=64, depth=4, num_heads=4, cached_layer_indices=range(4),
                                register_attention_block_indices=[])
        # The default fusion ignores the latent, which would hide a missing recurrence.
        model.token_fusion.weight[:, 64:].normal_(std=0.04)
        images = torch.rand(2, 3, 32, 48)
    mapper = loopmap.LoopMapper(model, device="cpu", accelerate="off", memory_efficient="off")
    runner = LoopRunner()
    depths = {}
    for budget, cutoff, expected in [(1, None, 1), (3, None, 3), (4, 1e6, 2), (3, 0.0, 3)]:
        stopping = False if cutoff is None else loopmap.AdaptiveStoppingConfig(cutoff=cutoff, max_steps=budget)
        ref = mapper.loop(images, max_steps=budget, adaptive_stopping=stopping).stop_result
        result = runner.run_refinement(LoopMapAdapter(model, cutoff), images, num_loops=budget)
        assert result.refinement_steps == ref.refinement_steps == expected
        for field in ("camera_to_world", "intrinsics", "depth", "points"):
            torch.testing.assert_close(getattr(result, field), getattr(ref, field))
        depths[expected] = result.depth
    assert not torch.equal(depths[1], depths[3])
