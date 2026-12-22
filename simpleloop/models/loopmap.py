"""Optional adapter for facebookresearch/loopmap's single-scene PyTorch model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from loopmap import LoopMap, Reconstruction
    from loopmap.models.adaptive_stopping import AdaptiveStopping
    from loopmap.models.loopmap import LatentReplayInputs


@dataclass
class _Scene:
    images: torch.Tensor
    replay: LatentReplayInputs
    stopping: AdaptiveStopping | None
    latent: torch.Tensor | None = None
    outputs: list[torch.Tensor | None] | None = None
    patch_start: int = 0


@dataclass
class LoopMapAdapter:
    """Wrap an eval-mode LoopMap for LoopRunner.run_refinement.

    By default every scene runs exactly num_loops passes. With a cutoff, LoopMap's
    latent-change rule can end the run earlier. State lives only for one call.
    """

    model: LoopMap
    cutoff: float | None = None

    def encode(self, inputs: torch.Tensor, num_loops: int) -> _Scene:
        if self.model.training:
            raise ValueError("LoopMap inference requires model.eval()")
        if self.model.sequence_parallel_inference is not None:
            raise ValueError("LoopMapAdapter requires a single device")
        if (inputs.ndim != 4 or inputs.shape[1] != 3 or min(inputs.shape) == 0
                or not inputs.is_floating_point()):
            raise ValueError("expected a nonempty floating-point tensor [views, 3, height, width]")
        if any(size % self.model.patch_size for size in inputs.shape[-2:]):
            raise ValueError(f"height and width must be multiples of patch size {self.model.patch_size}")
        images = inputs.to(device=self.model.camera_token.device, dtype=torch.float32).unsqueeze(0)
        stopping = None
        if self.cutoff is not None:
            from loopmap import AdaptiveStoppingConfig
            from loopmap.models.adaptive_stopping import AdaptiveStopping

            config = AdaptiveStoppingConfig(cutoff=self.cutoff, max_steps=num_loops)
            stopping = AdaptiveStopping(config, 1, images.device)
        return _Scene(images, self.model.initialize_latent_state(images), stopping)

    def loop_step(self, state: _Scene, loop_idx: int) -> bool:
        # Only the latent is recurrent. Release the previous pass's dense features
        # before allocating the next set, even for a long refinement trajectory.
        state.outputs = None
        state.outputs, state.patch_start, state.latent = self.model.refine_latent_once(
            state.images, state.replay, state.latent
        )
        return state.stopping is not None and state.stopping.update(
            state.latent, state.patch_start, loop_idx + 1,
            accelerated=self.model.accelerated_inference is not None,
        )

    def decode(self, state: _Scene, num_loops: int) -> Reconstruction:
        from loopmap import Reconstruction
        from loopmap.inference import decode_cameras_and_points

        assert state.outputs is not None
        pose, depth = self.model.decode_refinement(state.images, state.outputs, state.patch_start)
        cameras, intrinsics, points = decode_cameras_and_points(pose, depth)
        return Reconstruction(camera_to_world=cameras[0], intrinsics=intrinsics[0],
                              depth=depth[0].float(), points=points[0], refinement_steps=num_loops)
