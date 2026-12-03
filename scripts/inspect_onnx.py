"""Inspect ONNX Runtime tensor metadata; does not infer preprocessing."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import onnxruntime as ort

def describe(path: Path) -> dict:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return {
        "path": str(path),
        "providers": session.get_providers(),
        "inputs": [{"name": x.name, "shape": x.shape, "type": x.type} for x in session.get_inputs()],
        "outputs": [{"name": x.name, "shape": x.shape, "type": x.type} for x in session.get_outputs()],
        "custom_metadata": session.get_modelmeta().custom_metadata_map,
    }

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.models:
        if not path.is_file(): parser.error(f"Model not found: {path}")
    print(json.dumps([describe(p) for p in args.models], indent=2, default=str))

if __name__ == "__main__":
    main()
