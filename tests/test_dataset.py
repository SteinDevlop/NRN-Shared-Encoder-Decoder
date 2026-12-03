import csv
import pytest
from PIL import Image
from sumi_nrn.data import TripletDataset

def make_image(path, size, mode):
    Image.new(mode, size).save(path)

def write_manifest(path, target_path="target/a.png"):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "sample_id", "original", "prediction_v6", "target", "source_id", "split"])
        writer.writeheader()
        writer.writerow({"sample_id":"a","original":"raw/a.png","prediction_v6":"pred/a.png",
                         "target":target_path,"source_id":"series1","split":"train"})

def prepare(root, target_size=(16, 12)):
    for folder in ("raw", "pred", "target"): (root / folder).mkdir()
    make_image(root / "raw/a.png", (16, 12), "L")
    make_image(root / "pred/a.png", (16, 12), "RGB")
    make_image(root / "target/a.png", target_size, "RGB")

def test_loads_aligned_triplet(tmp_path):
    prepare(tmp_path)
    manifest = tmp_path / "manifest.csv"
    write_manifest(manifest)
    item = TripletDataset(manifest, split="train", data_root=tmp_path)[0]
    assert item["original"].shape == (1, 12, 16)
    assert item["prediction_v6"].shape == (3, 12, 16)
    assert item["target"].shape == (3, 12, 16)

def test_rejects_misaligned_triplet(tmp_path):
    prepare(tmp_path, target_size=(15, 12))
    manifest = tmp_path / "manifest.csv"
    write_manifest(manifest)
    with pytest.raises(ValueError, match="Misaligned triplet"):
        TripletDataset(manifest, data_root=tmp_path)[0]
