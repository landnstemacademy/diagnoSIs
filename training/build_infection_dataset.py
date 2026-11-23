"""Build a skin-infection image classification dataset for YOLO11-cls.

Sources
-------
- Kaggle ``subirbiswas19/skin-disease-dataset`` (8 infection classes).
- Hugging Face ``raghad-murad/skin-disease-dataset`` (DermNet-style, infection
  classes only).
- Hugging Face ``Humayoun/SkinDisease`` (DermNet-style, infection classes only).

Source labels are mapped onto one shared infection taxonomy (``CLASS_MAP``).
Images are re-encoded to RGB JPEG, which also drops EXIF metadata. Exact and
near-exact duplicates (same 64-bit difference hash) are removed across sources
before the split, so one photo cannot land in both train and val.

Output layout (what ``ultralytics`` expects for classification)::

    data/infection_cls/{train,val,test}/<class>/<image>.jpg

Usage::

    uv run --group train python training/build_infection_dataset.py
"""

from __future__ import annotations

import argparse
import io
import json
import random
import shutil
import urllib.request
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "infection_cls"

KAGGLE_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/subirbiswas19/skin-disease-dataset"
)

# (source, source label) -> target class. Anything not listed is ignored.
CLASS_MAP: dict[tuple[str, str], str] = {
    # Kaggle subirbiswas19/skin-disease-dataset
    ("kaggle", "BA- cellulitis"): "cellulitis_impetigo",
    ("kaggle", "BA-impetigo"): "cellulitis_impetigo",
    ("kaggle", "FU-athlete-foot"): "tinea_ringworm",
    ("kaggle", "FU-ringworm"): "tinea_ringworm",
    ("kaggle", "FU-nail-fungus"): "nail_fungus",
    ("kaggle", "VI-chickenpox"): "chickenpox",
    ("kaggle", "VI-shingles"): "shingles",
    ("kaggle", "PA-cutaneous-larva-migrans"): "cutaneous_larva_migrans",
    # HF raghad-murad/skin-disease-dataset
    ("raghad", "Cellulitis Impetigo and other Bacterial Infections"): "cellulitis_impetigo",
    ("raghad", "Nail Fungus and other Nail Disease"): "nail_fungus",
    ("raghad", "Herpes HPV and other STDs Photos"): "herpes_hpv",
    # HF Humayoun/SkinDisease
    ("humayoun", "Tinea Ringworm Candidiasis"): "tinea_ringworm",
    ("humayoun", "Nail Fungus"): "nail_fungus",
    ("humayoun", "Warts Molluscum"): "warts_molluscum",
}

HF_SOURCES = {
    "raghad": (
        "raghad-murad/skin-disease-dataset",
        ["default/train/0000.parquet", "default/train/0001.parquet"],
    ),
    "humayoun": (
        "Humayoun/SkinDisease",
        [
            "default/train/0000.parquet",
            "default/train/0001.parquet",
            "default/test/0000.parquet",
        ],
    ),
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def iter_kaggle() -> Iterator[tuple[str, bytes]]:
    zip_path = RAW_DIR / "kaggle_skin_disease.zip"
    if not zip_path.exists():
        print(f"Downloading {KAGGLE_URL}")
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(KAGGLE_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            path = Path(name)
            if path.suffix.lower() not in IMAGE_EXTS:
                continue
            yield path.parent.name, zf.read(name)


def iter_hf(source: str) -> Iterator[tuple[str, bytes]]:
    repo_id, files = HF_SOURCES[source]
    for filename in files:
        local = hf_hub_download(
            repo_id,
            filename,
            repo_type="dataset",
            revision="refs/convert/parquet",
            cache_dir=RAW_DIR / "hf",
        )
        pf = pq.ParquetFile(local)
        label_names = _hf_label_names(pf)
        for batch in pf.iter_batches(batch_size=128, columns=["image", "label"]):
            for row in batch.to_pylist():
                yield label_names[row["label"]], row["image"]["bytes"]


def _hf_label_names(pf: pq.ParquetFile) -> list[str]:
    meta = pf.schema_arrow.metadata or {}
    info = json.loads(meta[b"huggingface"])
    return info["info"]["features"]["label"]["names"]


def dhash(img: Image.Image, size: int = 8) -> int:
    small = img.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    px = list(small.getdata())
    bits = 0
    for row in range(size):
        for col in range(size):
            left = px[row * (size + 1) + col]
            right = px[row * (size + 1) + col + 1]
            bits = (bits << 1) | (left > right)
    return bits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-per-class", type=int, default=600)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.10)
    parser.add_argument("--max-side", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    # Decode, normalise, dedupe.
    seen: set[int] = set()
    samples: dict[str, list[tuple[str, bytes]]] = defaultdict(list)
    stats: Counter[str] = Counter()
    sources = {"kaggle": iter_kaggle(), **{s: iter_hf(s) for s in HF_SOURCES}}
    for source, rows in sources.items():
        for src_label, raw in rows:
            target = CLASS_MAP.get((source, src_label))
            if target is None:
                continue
            try:
                img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
            except Exception:  # noqa: BLE001 - skip unreadable images
                stats["unreadable"] += 1
                continue
            h = dhash(img)
            if h in seen:
                stats["duplicate"] += 1
                continue
            seen.add(h)
            img.thumbnail((args.max_side, args.max_side))
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=92)  # re-encode: no EXIF carried over
            samples[target].append((source, buf.getvalue()))
            stats[f"{source}:{target}"] += 1

    # Stratified split.
    rng = random.Random(args.seed)
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    summary: dict[str, dict[str, int]] = {}
    for cls, items in sorted(samples.items()):
        rng.shuffle(items)
        items = items[: args.max_per_class]
        n = len(items)
        n_test = max(1, round(n * args.test_frac))
        n_val = max(1, round(n * args.val_frac))
        splits = {
            "test": items[:n_test],
            "val": items[n_test : n_test + n_val],
            "train": items[n_test + n_val :],
        }
        summary[cls] = {k: len(v) for k, v in splits.items()}
        for split, split_items in splits.items():
            d = OUT_DIR / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for i, (source, data) in enumerate(split_items):
                (d / f"{source}_{i:05d}.jpg").write_bytes(data)

    print(json.dumps({"stats": dict(stats), "splits": summary}, indent=2))
    (OUT_DIR / "manifest.json").write_text(
        json.dumps({"stats": dict(stats), "splits": summary, "args": vars(args)}, indent=2)
    )


if __name__ == "__main__":
    main()
