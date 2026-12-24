# LoopMap test data for multi-view 3D reconstruction

Only [the LoopMap scene tests](../../test_scenes.py) use these RGB sequences.
They have no text prompts, language-model labels or ground-truth geometry.
The tests compare SimpleLoop with the official LoopMapper on identical inputs.

| Pi3 demo video | Views | Resolution per view | Local input |
|---|---:|---:|---|
| House | 8 | 672 × 384 | `house.npz` |
| Valley | 11 | 672 × 384 | `valley.npz` |
| Parkour | 6 | 672 × 384 | `parkour.npz` |

## Source and preparation

The videos come from the [Pi3 Gradio examples](https://github.com/yyfz/Pi3/tree/a65e87ee9fb84ee4fd7a15ff8d8a26d16119da99/examples/gradio_examples)
by Wang et al. [Pi3's license notes](https://github.com/yyfz/Pi3/blob/a65e87ee9fb84ee4fd7a15ff8d8a26d16119da99/README.md#-license)
describe code and weights. They do not specify separate redistribution terms for
these videos. Git tracks the [source and SHA-256 checksums](manifest.json) and
the preparation script. Video files and decoded frames stay local.

Run one of these commands from the repository root with NumPy and OpenCV
(`opencv-python-headless` or `opencv-python`) installed.

```bash
# Download the three MP4s from the pinned Pi3 revision into a temporary directory
python tests/data/loopmap/prepare.py --download

# Or use a local Pi3 checkout offline
python tests/data/loopmap/prepare.py --video-dir /path/to/Pi3/examples/gradio_examples
```

The script verifies each MP4 before decoding all frames in order, without
resizing or sampling. It writes one compressed NPZ per scene in this directory.
The `rgb` array has dtype `uint8` and shape `[views, 384, 672, 3]`.

## Run the six CUDA checks

Install [LoopMap](../../../docs/user_guide/supported_models.md#loopmap-3d-reconstruction)
and place the released weights at `ckpts/model.safetensors`. Use
`LOOPMAP_CHECKPOINT` for a different checkpoint path and `LOOPMAP_INPUTS`
for an existing directory of prepared NPZs.

```bash
python -m pytest -v -rs tests/test_scenes.py
```

Each scene runs at four fixed passes and with adaptive stopping (cutoff 0.2,
maximum 16 passes). All three sequences should stop at pass five with the
tested weights and optional optimizations disabled. The tests also compare
each adaptive result with a fixed five-pass replay. Pytest runs offline and
skips checks when CUDA, LoopMap, weights or the relevant inputs are missing.
