# NRN Shared Encoder-Decoder

Independent residual refinement network for manga colorization. Pipeline:

`original grayscale + frozen V6 prediction + Sobel edge map → shared NRN → refined RGB`

V6 remains an external, immutable base model. This project does not fine-tune or modify its weights.

## Repository contents

- Lightweight shared encoder-decoder with residual RGB head and confidence gate.
- Strength-controlled residual composer.
- Local triplet dataset loader using `NRN_DATA_ROOT`.
- V6 ONNX artifact downloader and ONNX tensor-metadata inspector.
- Unit tests and the roadmap in [PLAN_TRABAJO.md](PLAN_TRABAJO.md).

## Dataset and model weights stay outside Git

The manga dataset, V6 predictions, color references, checkpoints and ONNX weights are local/external artifacts. They must not be committed to GitHub. See [DATASET.md](DATASET.md).

## V6 base model

The upstream model card documents FastViT-SA36 + DualSemanticSAM Guide + UNet V6 Decoder, 512×512 training resolution, 768×768 default inference, and a high-level grayscale → resize → zero SAM guide → generator → resize-back pipeline. It lists both `v6_generator.onnx` and `v6_sam_encoder.onnx`.

See [BASE_MODEL_CONTRACT.md](BASE_MODEL_CONTRACT.md). The exact tensor names, shapes, dtypes, channel order and normalization must be verified from the official inference script and ONNX metadata before implementing a replacement adapter.

Download the artifacts locally:

```bash
python -m pip install -e ".[base]"
python scripts/download_base_models.py
python scripts/inspect_onnx.py models/manga-light-colorizer/v6_generator.onnx models/manga-light-colorizer/v6_sam_encoder.onnx
```

The generator download defaults to the release URL supplied by the project owner. The SAM encoder URL follows the artifact path documented in the model card. Both URLs can be overridden with environment variables; optional SHA-256 pins are supported.

## Install and test

Python 3.10+ and PyTorch 2.x:

```bash
python -m pip install -e ".[dev,base]"
pytest
```

## Local dataset

Set `NRN_DATA_ROOT` to the dataset root and provide a CSV manifest with columns:
`sample_id,original,prediction_v6,target,source_id,split`.

```python
from sumi_nrn.data import TripletDataset

dataset = TripletDataset("manifests/dataset_manifest.csv", split="train")
sample = dataset[0]
```

All image paths in the manifest are relative to `NRN_DATA_ROOT` unless absolute. Triplets must be spatially aligned; the loader fails rather than silently resizing a mismatched target.

## NRN inference contract

The current model accepts a float tensor shaped `[N, 5, H, W]`:
- channel 0: grayscale original in [0, 1]
- channels 1–3: V6 RGB output in [0, 1]
- channel 4: normalized Sobel edge map in [0, 1]

Spatial dimensions must be divisible by 8. The model returns an RGB residual and a one-channel confidence gate. At `strength=0`, the composer returns the base V6 prediction unchanged.

## License and attribution

The upstream model card declares the V6 weights under CC BY-NC-SA 4.0 and the upstream inference code under GPL-3.0. Review those terms before redistribution, derivative model releases or commercial use. This repository must preserve attribution and document the provenance/licensing of training references.
