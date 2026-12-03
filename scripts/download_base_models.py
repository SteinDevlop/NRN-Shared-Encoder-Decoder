"""Download Manga Light Colorizer V6 ONNX artifacts outside Git."""
from __future__ import annotations
import hashlib, os, sys, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("NRN_MODEL_DIR", ROOT / "models" / "manga-light-colorizer"))
ARTIFACTS = {
    "v6_generator.onnx": (
        os.environ.get("NRN_V6_GENERATOR_URL", "https://github.com/sharky172/manga-light-colorizer/releases/download/v1/v6_generator.onnx"),
        os.environ.get("NRN_V6_GENERATOR_SHA256"),
    ),
    "v6_sam_encoder.onnx": (
        os.environ.get("NRN_V6_SAM_URL", "https://huggingface.co/sharky172/manga-light-colorizer/resolve/main/models/v6_sam_encoder.onnx"),
        os.environ.get("NRN_V6_SAM_SHA256"),
    ),
}

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def download(url: str, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "SUMI-NRN/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

def main() -> int:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for filename, (url, expected_sha) in ARTIFACTS.items():
        destination = MODEL_DIR / filename
        if not destination.exists():
            print(f"Downloading {filename} ...")
            download(url, destination)
        actual_sha = sha256_file(destination)
        if expected_sha and actual_sha.lower() != expected_sha.lower():
            destination.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 mismatch for {filename}: expected {expected_sha}, got {actual_sha}")
        print(f"{filename}: {actual_sha}")
    print(f"Artifacts stored locally in {MODEL_DIR}; do not commit this directory.")
    return 0

if __name__ == "__main__":
    try: raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
