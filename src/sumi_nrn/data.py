"""Load aligned NRN triplets from a local manifest; images never belong in Git."""
from __future__ import annotations
import csv, os
from pathlib import Path
from typing import Any
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

REQUIRED_COLUMNS = {"sample_id", "original", "prediction_v6", "target", "source_id", "split"}

class TripletDataset(Dataset):
    """Manifest-backed dataset rooted at NRN_DATA_ROOT; no implicit image resizing."""
    def __init__(self, manifest: str | Path, split: str | None = None, data_root: str | Path | None = None) -> None:
        self.root = Path(data_root or os.environ.get("NRN_DATA_ROOT", ".")).expanduser()
        manifest_path = Path(manifest).expanduser()
        if not manifest_path.is_absolute():
            manifest_path = self.root / manifest_path
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")
        with manifest_path.open("r", newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"Manifest missing columns: {sorted(missing)}")
            rows = list(reader)
        self.rows = [row for row in rows if split is None or row["split"] == split]
        if not self.rows:
            raise ValueError(f"No samples found for split={split!r}")
        ids = [row["sample_id"] for row in self.rows]
        if len(ids) != len(set(ids)):
            raise ValueError("sample_id values must be unique within the selected split")

    def __len__(self) -> int:
        return len(self.rows)

    def _resolve(self, value: str) -> Path:
        path = Path(value).expanduser()
        return path if path.is_absolute() else self.root / path

    @staticmethod
    def _tensor(path: Path, mode: str) -> torch.Tensor:
        with Image.open(path) as image:
            array = np.asarray(image.convert(mode), dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array.copy())
        return tensor.unsqueeze(0) if mode == "L" else tensor.permute(2, 0, 1)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        paths = {key: self._resolve(row[key]) for key in ("original", "prediction_v6", "target")}
        for name, path in paths.items():
            if not path.is_file():
                raise FileNotFoundError(f"{name} missing for {row['sample_id']}: {path}")
        original = self._tensor(paths["original"], "L")
        prediction = self._tensor(paths["prediction_v6"], "RGB")
        target = self._tensor(paths["target"], "RGB")
        sizes = {tuple(t.shape[-2:]) for t in (original, prediction, target)}
        if len(sizes) != 1:
            raise ValueError(
                f"Misaligned triplet {row['sample_id']}: "
                f"original={tuple(original.shape[-2:])}, "
                f"prediction={tuple(prediction.shape[-2:])}, target={tuple(target.shape[-2:])}"
            )
        return {"sample_id": row["sample_id"], "source_id": row["source_id"], "split": row["split"],
                "original": original, "prediction_v6": prediction, "target": target}
