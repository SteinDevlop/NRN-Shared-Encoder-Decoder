# NRN Shared Encoder-Decoder

Independent residual refinement network for manga colorization. The intended pipeline is:

`grayscale manga + frozen Manga Light Colorizer V6 prediction + Sobel edges → NRN → refined RGB`

The base colorizer is deliberately external: this repository does not modify or fine-tune V6.

## Current status

This repository is at the foundation stage. It contains:
- A lightweight shared encoder-decoder with residual skip connections.
- A residual RGB head initialized to produce zero corrections.
- A confidence gate and strength-controlled residual composer.
- Unit tests for shapes, identity behavior, and gradient flow.
- The full implementation roadmap in [PLAN_TRABAJO.md](PLAN_TRABAJO.md).

Dataset generation, V6 ONNX integration, training, evaluation, and export are not implemented yet. The exact V6 preprocessing contract must be audited before connecting the base model.

## Input contract

The model accepts a float tensor shaped `[N, 5, H, W]`:
- channel 0: grayscale manga, normalized to [0, 1]
- channels 1–3: V6 RGB prediction, normalized to [0, 1]
- channel 4: normalized Sobel edge map, [0, 1]

Spatial dimensions must be divisible by 8 for the current three-level encoder. Output is an RGB residual and a one-channel confidence gate.

## Quickstart

Python 3.10+ and PyTorch 2.x:

```bash
python -m pip install -e ".[dev]"
pytest
```

```python
import torch
from sumi_nrn import NRNConfig, SharedEncoderDecoderNRN, compose_refinement

model = SharedEncoderDecoderNRN(NRNConfig())
inputs = torch.rand(1, 5, 256, 256)
base_rgb = inputs[:, 1:4]

residual, gate = model(inputs)
refined = compose_refinement(base_rgb, residual, gate, strength=0.5)
```

The model starts as an identity refinement because the residual head is zero-initialized. At `strength=0`, the composer returns the base prediction exactly.

## Design constraints

- V6 remains frozen and external.
- No hard edge mask is applied; edge information is supplied as a feature.
- The first version uses one shared residual head. Specialized heads are deferred until experiments justify them.
- CPU inference is a deployment requirement; performance must be measured before release.
- The NRN must remain optional, with a reliable fallback to the V6 output.

See [PLAN_TRABAJO.md](PLAN_TRABAJO.md) for phases, tasks, acceptance criteria, milestones, and risks.
