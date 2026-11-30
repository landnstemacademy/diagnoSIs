"""Build a skin-infection image classification dataset for YOLO11-cls.

Sources
-------
- Kaggle ``subirbiswas19/skin-disease-dataset`` (8 infection classes, CC0).
- Kaggle ``joydippaul/mpox-skin-lesion-dataset-version-20-msld-v20`` (MSLD v2.0,
  CC BY-NC 4.0): mpox, chickenpox, measles, cowpox, hand-foot-mouth disease and
  healthy skin. Only the original images are used, never the augmented copies.
- Hugging Face ``raghad-murad/skin-disease-dataset`` (DermNet subset, Apache 2.0).
- Hugging Face ``Humayoun/SkinDisease`` (DermNet subset).
- Hugging Face ``Muzmmillcoste/dermnet`` (full 23-class DermNet copy, MIT).
- Hugging Face ``Layered-Labs/Fitzpatrick17k`` (Fitzpatrick17k, CC BY-NC-SA 3.0):
  niche infections and infestations, each photo labeled with a Fitzpatrick skin
  type. Images its quality check marks as wrongly labeled are skipped.

Source labels are mapped onto one shared taxonomy (``CLASS_MAP``). DermNet's mixed
"Scabies Lyme Disease and other Infestations and Bites" and "Exanthems and Drug
Eruptions" classes are left out because the finer classes below (scabies, Lyme
disease, tick bite, measles...) now cover them more precisely.

Images are re-encoded to RGB JPEG, which also drops EXIF metadata. Exact and
near-exact duplicates (same 64-bit difference hash) are removed across sources
before the split. When a source records which patient a photo came from (MSLD),
all of that patient's photos go to the same split. Fitzpatrick17k images carry
their skin type in the file name (``_ft1`` to ``_ft6``) so accuracy can be
checked by skin tone.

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
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "infection_cls"

KAGGLE_DATASETS = {
    "kaggle": ("subirbiswas19/skin-disease-dataset", "kaggle_skin_disease.zip"),
    "msld": ("joydippaul/mpox-skin-lesion-dataset-version-20-msld-v20", "msld_v2.zip"),
}

# (source, source label) -> target class. Anything not listed is ignored.
CLASS_MAP: dict[tuple[str, str], str] = {
    # --- Bacterial -------------------------------------------------------------
    ("kaggle", "BA- cellulitis"): "cellulitis_impetigo",
    ("kaggle", "BA-impetigo"): "cellulitis_impetigo",
    (
        "raghad",
        "Cellulitis Impetigo and other Bacterial Infections",
    ): "cellulitis_impetigo",
    (
        "dermnet",
        "Cellulitis Impetigo and other Bacterial Infections",
    ): "cellulitis_impetigo",
    ("fitz", "folliculitis"): "folliculitis",
    ("fitz", "paronychia"): "paronychia",
    # --- Fungal ----------------------------------------------------------------
    ("kaggle", "FU-athlete-foot"): "tinea_ringworm",
    ("kaggle", "FU-ringworm"): "tinea_ringworm",
    ("humayoun", "Tinea Ringworm Candidiasis"): "tinea_ringworm",
    (
        "dermnet",
        "Tinea Ringworm Candidiasis and other Fungal Infections",
    ): "tinea_ringworm",
    ("kaggle", "FU-nail-fungus"): "nail_fungus",
    ("raghad", "Nail Fungus and other Nail Disease"): "nail_fungus",
    ("humayoun", "Nail Fungus"): "nail_fungus",
    ("dermnet", "Nail Fungus and other Nail Disease"): "nail_fungus",
    # --- Viral -----------------------------------------------------------------
    ("kaggle", "VI-chickenpox"): "chickenpox",
    ("msld", "Chickenpox"): "chickenpox",
    ("kaggle", "VI-shingles"): "shingles",
    ("raghad", "Herpes HPV and other STDs Photos"): "herpes_hpv",
    ("dermnet", "Herpes HPV and other STDs Photos"): "herpes_hpv",
    ("humayoun", "Warts Molluscum"): "warts_molluscum",
    ("dermnet", "Warts Molluscum and other Viral Infections"): "warts_molluscum",
    ("msld", "Monkeypox"): "mpox",
    ("msld", "Measles"): "measles",
    ("msld", "Cowpox"): "cowpox",
    ("msld", "HFMD"): "hand_foot_mouth",
    # --- Parasites, infestations and tick-borne --------------------------------
    ("fitz", "scabies"): "scabies",
    ("fitz", "pediculosis lids"): "lice",
    ("fitz", "tungiasis"): "tungiasis",
    ("fitz", "myiasis"): "myiasis",
    ("kaggle", "PA-cutaneous-larva-migrans"): "larva_migrans_nematode",
    ("fitz", "nematode infection"): "larva_migrans_nematode",
    ("fitz", "lyme disease"): "lyme_disease",
    ("fitz", "tick bite"): "tick_bite",
    # --- Reference class -------------------------------------------------------
    ("msld", "Healthy"): "healthy_skin",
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
    "dermnet": (
        "Muzmmillcoste/dermnet",
        [
            "default/train/0000.parquet",
            "default/train/0001.parquet",
            "default/train/0002.parquet",
            "default/test/0000.parquet",
        ],
    ),
}
FITZ_REPO = "Layered-Labs/Fitzpatrick17k"
FITZ_FILES = [f"default/train/000{i}.parquet" for i in range(3)]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass(frozen=True, slots=True)
class Raw:
    label: str
    data: bytes
    group: str | None = None  # same patient -> same split
    tag: str = ""  # extra file-name tag, e.g. "ft3" for Fitzpatrick skin type 3


def _kaggle_zip(source: str) -> Path:
    ref, name = KAGGLE_DATASETS[source]
    path = RAW_DIR / name
    if not path.exists():
        url = f"https://www.kaggle.com/api/v1/datasets/download/{ref}"
        print(f"Downloading {url}")
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def iter_kaggle() -> Iterator[Raw]:
    with zipfile.ZipFile(_kaggle_zip("kaggle")) as zf:
        for name in zf.namelist():
            path = Path(name)
            if path.suffix.lower() in IMAGE_EXTS:
                yield Raw(path.parent.name, zf.read(name))


def iter_msld() -> Iterator[Raw]:
    # Every fold holds the same original images; fold1 (train+valid+test) is all of them.
    prefix = "Original Images/Original Images/FOLDS/fold1/"
    with zipfile.ZipFile(_kaggle_zip("msld")) as zf:
        for name in zf.namelist():
            path = Path(name)
            if not name.startswith(prefix) or path.suffix.lower() not in IMAGE_EXTS:
                continue
            patient = "_".join(path.stem.split("_")[:2])  # e.g. MKP_01_03 -> MKP_01
            yield Raw(path.parent.name, zf.read(name), group=f"msld:{patient}")


def _hf_file(repo_id: str, filename: str) -> str:
    return hf_hub_download(
        repo_id,
        filename,
        repo_type="dataset",
        revision="refs/convert/parquet",
        cache_dir=RAW_DIR / "hf",
    )


def iter_hf(source: str) -> Iterator[Raw]:
    repo_id, files = HF_SOURCES[source]
    for filename in files:
        pf = pq.ParquetFile(_hf_file(repo_id, filename))
        meta = json.loads((pf.schema_arrow.metadata or {})[b"huggingface"])
        names = meta["info"]["features"]["label"]["names"]
        for batch in pf.iter_batches(batch_size=128, columns=["image", "label"]):
            for row in batch.to_pylist():
                yield Raw(names[row["label"]], row["image"]["bytes"])


def iter_fitz() -> Iterator[Raw]:
    cols = ["image", "label", "fitzpatrick_scale", "qc"]
    for filename in FITZ_FILES:
        pf = pq.ParquetFile(_hf_file(FITZ_REPO, filename))
        for batch in pf.iter_batches(batch_size=128, columns=cols):
            for row in batch.to_pylist():
                if ("fitz", row["label"]) not in CLASS_MAP:
                    continue
                if row["qc"] and row["qc"].startswith("3"):  # "3 Wrongly labelled"
                    continue
                ft = row["fitzpatrick_scale"]
                tag = f"ft{ft}" if ft and 1 <= ft <= 6 else "ftx"
                yield Raw(row["label"], row["image"]["bytes"], tag=tag)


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


@dataclass(slots=True)
class Sample:
    source: str
    group: str
    tag: str
    data: bytes


def split_by_group(
    items: list[Sample], test_frac: float, val_frac: float, rng: random.Random
) -> dict[str, list[Sample]]:
    """Assigns whole groups (patients) to test, then val, then train."""
    groups: dict[str, list[Sample]] = defaultdict(list)
    for s in items:
        groups[s.group].append(s)
    keys = list(groups)
    rng.shuffle(keys)
    n = len(items)
    targets = {"test": max(1, round(n * test_frac)), "val": max(1, round(n * val_frac))}
    out: dict[str, list[Sample]] = {"test": [], "val": [], "train": []}
    for key in keys:
        for split in ("test", "val"):
            if len(out[split]) < targets[split]:
                out[split].extend(groups[key])
                break
        else:
            out["train"].extend(groups[key])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-per-class", type=int, default=600)
    parser.add_argument("--min-per-class", type=int, default=50)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--max-side", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    # Decode, normalise, dedupe.
    seen: set[int] = set()
    samples: dict[str, list[Sample]] = defaultdict(list)
    stats: Counter[str] = Counter()
    sources: dict[str, Iterator[Raw]] = {
        "kaggle": iter_kaggle(),
        "msld": iter_msld(),
        **{s: iter_hf(s) for s in HF_SOURCES},
        "fitz": iter_fitz(),
    }
    uid = 0
    for source, rows in sources.items():
        for raw in rows:
            target = CLASS_MAP.get((source, raw.label))
            if target is None:
                continue
            try:
                img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw.data))).convert(
                    "RGB"
                )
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
            uid += 1
            group = raw.group or f"{source}:{uid}"
            samples[target].append(Sample(source, group, raw.tag, buf.getvalue()))
            stats[f"{source}:{target}"] += 1

    # Group-aware stratified split.
    rng = random.Random(args.seed)
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    summary: dict[str, dict[str, int]] = {}
    dropped: dict[str, int] = {}
    for cls, items in sorted(samples.items()):
        if len(items) < args.min_per_class:
            dropped[cls] = len(items)
            continue
        rng.shuffle(items)
        items = items[: args.max_per_class]
        splits = split_by_group(items, args.test_frac, args.val_frac, rng)
        summary[cls] = {k: len(v) for k, v in splits.items()}
        for split, split_items in splits.items():
            d = OUT_DIR / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for i, s in enumerate(split_items):
                tag = f"_{s.tag}" if s.tag else ""
                (d / f"{s.source}{tag}_{i:05d}.jpg").write_bytes(s.data)

    report = {"stats": dict(stats), "splits": summary, "dropped_small": dropped}
    print(json.dumps(report, indent=2))
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(report | {"args": vars(args)}, indent=2)
    )


if __name__ == "__main__":
    main()
