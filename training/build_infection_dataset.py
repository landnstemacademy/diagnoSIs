"""Build the skin-infection image classification dataset (viral/parasitic focus).

Sources (check each license before any commercial use; two are non-commercial)
-----------------------------------------------------------------------------
- Kaggle ``subirbiswas19/skin-disease-dataset`` (CC0).
- Kaggle MSLD v2.0 (CC BY-NC 4.0), original images only.
- HF ``Muzmmillcoste/dermnet`` and ``Humayoun/SkinDisease`` (DermNet copies).
- HF ``Layered-Labs/Fitzpatrick17k`` (CC BY-NC-SA 3.0), cleaned "-C" rows only.
- Google SCIN (SCIN Data Use License): phone photos whose leading dermatologist
  label has a weight of at least 0.5. Only matching images are downloaded.

DermNet's folder names are too broad to use as labels: its "Nail Fungus" folder
is mostly nail psoriasis and trauma, and "Warts Molluscum" holds herpes, shingles
and chickenpox. Labels come from the diagnosis in each file name instead
(``DERMNET_RULES``); files that match no rule are skipped.

Leakage control: exact duplicates are dropped. Photos from one patient or case,
neighbouring DermNet file numbers, and visually near-identical photos are grouped,
and a group never spans two splits. Minority classes are oversampled in train only.

Usage::

    uv run --group train python training/build_infection_dataset.py
"""

from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import random
import re
import shutil
import urllib.error
import urllib.request
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "infection_cls"

FOCUS = {
    "viral": [
        "chickenpox", "cowpox", "hand_foot_mouth", "herpes_simplex", "measles",
        "molluscum", "mpox", "shingles", "viral_exanthem", "warts",
    ],
    "parasitic": [
        "insect_bite", "larva_migrans_nematode", "lice", "myiasis", "scabies",
        "tick_bite", "tungiasis",
    ],
}  # fmt: skip

KAGGLE_LABELS = {
    "BA- cellulitis": "cellulitis_impetigo",
    "BA-impetigo": "cellulitis_impetigo",
    "FU-athlete-foot": "tinea_ringworm",
    "FU-ringworm": "tinea_ringworm",
    "FU-nail-fungus": "nail_fungus",
    "VI-chickenpox": "chickenpox",
    "VI-shingles": "shingles",
    "PA-cutaneous-larva-migrans": "larva_migrans_nematode",
}
MSLD_LABELS = {
    "Chickenpox": "chickenpox",
    "Monkeypox": "mpox",
    "Measles": "measles",
    "Cowpox": "cowpox",
    "HFMD": "hand_foot_mouth",
    "Healthy": "healthy_skin",
}
FITZ_LABELS = {
    "folliculitis": "folliculitis",
    "paronychia": "paronychia",
    "scabies": "scabies",
    "pediculosis lids": "lice",
    "tungiasis": "tungiasis",
    "myiasis": "myiasis",
    "nematode infection": "larva_migrans_nematode",
    "lyme disease": "lyme_disease",
    "tick bite": "tick_bite",
}
SCIN_LABELS = {
    "Herpes Zoster": "shingles",
    "Herpes Simplex": "herpes_simplex",
    "Molluscum Contagiosum": "molluscum",
    "Verruca vulgaris": "warts",
    "Viral Exanthem": "viral_exanthem",
    "Hand foot and mouth disease": "hand_foot_mouth",
    "Scabies": "scabies",
    "Cutaneous larva migrans": "larva_migrans_nematode",
    "Insect Bite": "insect_bite",
    "Folliculitis": "folliculitis",
    "Impetigo": "cellulitis_impetigo",
    "Cellulitis": "cellulitis_impetigo",
    "Tinea": "tinea_ringworm",
    "Tinea Versicolor": "tinea_versicolor",
}

# First match wins; None means "skip". Keys match the start of the file name.
DERMNET_RULES: list[tuple[str, str | None]] = [
    (r"warts-(cryotherapy|treatment)|tinea-(laboratory|nigra|border)", None),
    (r"herpes-gestationis", None),
    (r"herpes-zoster", "shingles"),
    (r"(genital-)?herpe|eczema-herpeticum", "herpes_simplex"),
    (r"warts|genital-warts|periungual-warts", "warts"),
    (r"molluscum", "molluscum"),
    (r"varicella", "chickenpox"),
    (r"hand-foot-mouth", "hand_foot_mouth"),
    (r"monkey-pox", "mpox"),
    (r"measles", "measles"),
    (r"viral-exanthem|erythema-infectiosum|roseola|gianotti|unilateral-lat", "viral_exanthem"),
    (r"scabies", "scabies"),
    (r"(pubic|head)-lice|pediculosis", "lice"),
    (r"cutaneous-larva", "larva_migrans_nematode"),
    (r"myiasis", "myiasis"),
    (r"tick-bite", "tick_bite"),
    (r"lyme", "lyme_disease"),
    (r"biting-insects|flea-bites|fire-ants|chigger|stinging-insects|ants", "insect_bite"),
    (r"impetigo|cellulitis|erysipelas|ecthyma", "cellulitis_impetigo"),
    (r"(staphylococcal-|pseudomonas-)?folliculitis|sycosis", "folliculitis"),
    (r"(acute|chronic)-paronychia", "paronychia"),
    (r"tinea-versicolor", "tinea_versicolor"),
    (r"tinea|kerion|majocchi", "tinea_ringworm"),
    (r"candid", "candidiasis"),
    (r"[a-z-]*onychomycosis", "nail_fungus"),
]
# Only inside the nail folder: common non-infectious nail problems (a look-alike class).
NAIL_OTHER = re.compile(
    r"psoriasis|lichen-planus|alopecia|onycholysis|habit-tic|trauma|median-nail|ridging"
    r"|eczema-nail|beaus|koilonychia|nail-distal|yellow-nails|twenty-nail|ingrown"
)

DERMNET_SOURCES = {
    "dermnet": (
        "Muzmmillcoste/dermnet",
        [f"default/train/000{i}.parquet" for i in range(3)] + ["default/test/0000.parquet"],
    ),
    "humayoun": (
        "Humayoun/SkinDisease",
        [f"default/train/000{i}.parquet" for i in range(2)] + ["default/test/0000.parquet"],
    ),
}
DERMNET_FOLDERS = re.compile(r"Warts|Herpes|Scabies|Exanthem|Cellulitis|Tinea|Nail")
FITZ_FILES = [f"default/train/000{i}.parquet" for i in range(3)]
SCIN_URL = "https://storage.googleapis.com/dx-scin-public-data/"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass(slots=True)
class Sample:
    source: str
    target: str
    data: bytes
    group: str = ""  # same patient/case/file block -> same split
    tag: str = ""  # "ft1".."ft6": Fitzpatrick skin type, when known


def _fetch(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return path


def _kaggle_zip(ref: str, name: str) -> Path:
    return _fetch(f"https://www.kaggle.com/api/v1/datasets/download/{ref}", RAW_DIR / name)


def _hf_rows(repo: str, filename: str, columns: list[str]) -> Iterator[tuple[pq.ParquetFile, dict]]:
    path = hf_hub_download(
        repo, filename, repo_type="dataset", revision="refs/convert/parquet",
        cache_dir=RAW_DIR / "hf",
    )  # fmt: skip
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=128, columns=columns):
        for row in batch.to_pylist():
            yield pf, row


def iter_kaggle() -> Iterator[Sample]:
    with zipfile.ZipFile(
        _kaggle_zip("subirbiswas19/skin-disease-dataset", "kaggle_skin_disease.zip")
    ) as zf:
        for name in zf.namelist():
            p = Path(name)
            if p.suffix.lower() in IMAGE_EXTS and p.parent.name in KAGGLE_LABELS:
                yield Sample("kaggle", KAGGLE_LABELS[p.parent.name], zf.read(name))


def iter_msld() -> Iterator[Sample]:
    prefix = "Original Images/Original Images/FOLDS/fold1/"  # each fold holds every original
    with zipfile.ZipFile(
        _kaggle_zip("joydippaul/mpox-skin-lesion-dataset-version-20-msld-v20", "msld_v2.zip")
    ) as zf:
        for name in zf.namelist():
            p = Path(name)
            if name.startswith(prefix) and p.suffix.lower() in IMAGE_EXTS:
                patient = "_".join(p.stem.split("_")[:2])
                yield Sample("msld", MSLD_LABELS[p.parent.name], zf.read(name), f"msld:{patient}")


def dermnet_label(filename: str, folder: str) -> str | None:
    name = filename.lower()
    for pattern, target in DERMNET_RULES:
        if re.match(pattern, name):
            return target
    if "Nail" in folder and NAIL_OTHER.match(name):
        return "nail_other"
    return None


def iter_dermnet(source: str) -> Iterator[Sample]:
    repo, files = DERMNET_SOURCES[source]
    for filename in files:
        names: list[str] = []
        for pf, row in _hf_rows(repo, filename, ["image", "label"]):
            if not names:
                meta = json.loads(pf.schema_arrow.metadata[b"huggingface"])
                names = meta["info"]["features"]["label"]["names"]
            folder = names[row["label"]]
            fname = Path(row["image"]["path"] or "").name
            target = dermnet_label(fname, folder) if DERMNET_FOLDERS.search(folder) else None
            if target is None:
                continue
            # DermNet numbers shots of one patient consecutively: keep blocks together.
            m = re.match(r"(.*?)[-_ ]*(\d+)\D*$", Path(fname).stem.lower())
            block = f"dn:{m[1]}:{int(m[2]) // 5}" if m else f"dn:{fname}"
            yield Sample(source, target, row["image"]["bytes"], block)


def iter_fitz() -> Iterator[Sample]:
    cols = ["image", "label", "fitzpatrick_scale", "qc", "in_fitzpatrick17k_c"]
    for filename in FITZ_FILES:
        for _, row in _hf_rows("Layered-Labs/Fitzpatrick17k", filename, cols):
            target = FITZ_LABELS.get(row["label"])
            if target is None or not row["in_fitzpatrick17k_c"]:
                continue
            if (row["qc"] or "").startswith("3"):  # "3 Wrongly labelled"
                continue
            ft = row["fitzpatrick_scale"] or 0
            tag = f"ft{ft}" if 1 <= ft <= 6 else ""
            yield Sample("fitz", target, row["image"]["bytes"], tag=tag)


def iter_scin() -> Iterator[Sample]:
    d = RAW_DIR / "scin"
    tables = {}
    for name in ("scin_cases", "scin_labels"):
        with _fetch(f"{SCIN_URL}dataset/{name}.csv", d / f"{name}.csv").open() as fh:
            tables[name] = {r["case_id"]: r for r in csv.DictReader(fh)}
    jobs: list[tuple[str, str, str, str]] = []
    for case_id, lab in tables["scin_labels"].items():
        weights = ast.literal_eval(lab["weighted_skin_condition_label"] or "{}")
        if not weights:
            continue
        top = max(weights, key=weights.get)
        case = tables["scin_cases"][case_id]
        if weights[top] < 0.5 or top not in SCIN_LABELS:
            continue
        ft = re.search(
            r"[1-6]",
            lab.get("dermatologist_fitzpatrick_skin_type_label_1") or case["fitzpatrick_skin_type"],
        )
        for i in (1, 2, 3):
            if case[f"image_{i}_path"]:
                tag = f"ft{ft[0]}" if ft else ""
                jobs.append((case[f"image_{i}_path"], SCIN_LABELS[top], case_id, tag))

    def get(key: str) -> Path | None:
        try:
            return _fetch(SCIN_URL + key, d / "images" / Path(key).name)
        except urllib.error.HTTPError as err:
            if err.code == 404:  # image since removed from the public bucket
                return None
            raise

    with ThreadPoolExecutor(12) as pool:
        paths = list(pool.map(get, [j[0] for j in jobs]))
    print(f"SCIN: {len(jobs)} images wanted, {paths.count(None)} no longer available")
    for (_, target, case_id, tag), path in zip(jobs, paths, strict=True):
        if path is not None:
            yield Sample("scin", target, path.read_bytes(), f"scin:{case_id}", tag)


def dhash(img: Image.Image, size: int = 8) -> int:
    small = img.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    px = np.asarray(small, dtype=np.int16)
    return int("".join("1" if b else "0" for b in (px[:, :-1] > px[:, 1:]).ravel()), 2)


def embed(samples: list[Sample]) -> np.ndarray:
    """ImageNet features, used only to spot near-identical photos."""
    from ultralytics import YOLO

    model = YOLO("yolo11s-cls.pt")
    feats = []
    for i in range(0, len(samples), 64):
        imgs = [Image.open(io.BytesIO(s.data)) for s in samples[i : i + 64]]
        feats += [f.cpu().numpy().ravel() for f in model.embed(imgs, imgsz=224, verbose=False)]
    x = np.stack(feats).astype(np.float32)
    x -= x.mean(axis=0)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def link_groups(samples: list[Sample], threshold: float) -> list[int]:
    """Union-find over shared group keys and near-identical photos."""
    parent = list(range(len(samples)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first: dict[str, int] = {}
    for i, s in enumerate(samples):
        if s.group:
            parent[find(i)] = find(first.setdefault(s.group, i))
    x = embed(samples)
    for i in range(0, len(x), 512):
        for a, b in zip(*np.where(x[i : i + 512] @ x.T >= threshold), strict=True):
            if a + i < b:
                parent[find(int(a) + i)] = find(int(b))
    return [find(i) for i in range(len(samples))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-per-class", type=int, default=600)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.20)
    parser.add_argument("--focus-min", type=int, default=300, help="train size for viral/parasitic")
    parser.add_argument("--other-min", type=int, default=150, help="train size for other classes")
    parser.add_argument("--max-repeat", type=int, default=6)
    parser.add_argument("--near-dup", type=float, default=0.90)
    parser.add_argument("--max-side", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    seen: dict[int, str] = {}
    samples: list[Sample] = []
    stats: Counter[str] = Counter()
    iters = (iter_kaggle(), iter_msld(), iter_dermnet("dermnet"), iter_dermnet("humayoun"),
             iter_fitz(), iter_scin())  # fmt: skip
    for rows in iters:
        for s in rows:
            try:
                img = ImageOps.exif_transpose(Image.open(io.BytesIO(s.data))).convert("RGB")
            except OSError:
                stats["unreadable"] += 1
                continue
            h = dhash(img)
            if h in seen:
                stats["duplicate"] += 1
                stats["duplicate_label_conflict"] += seen[h] != s.target
                continue
            seen[h] = s.target
            img.thumbnail((args.max_side, args.max_side))
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=92)  # re-encode: no EXIF carried over
            s.data = buf.getvalue()
            samples.append(s)
            stats[f"{s.source}:{s.target}"] += 1

    roots = link_groups(samples, args.near_dup)
    groups: dict[int, list[Sample]] = defaultdict(list)
    for s, root in zip(samples, roots, strict=True):
        groups[root].append(s)
    stats["groups"] = len(groups)
    stats["largest_group"] = max(map(len, groups.values()))

    # Whole groups go to one split, rarest classes first, so no photo family leaks.
    totals = Counter(s.target for s in samples)
    want = {
        c: {
            "test": round(min(n, args.max_per_class) * args.test_frac),
            "val": round(min(n, args.max_per_class) * args.val_frac),
        }
        for c, n in totals.items()
    }
    have: Counter[tuple[str, str]] = Counter()
    splits: dict[str, dict[str, list[Sample]]] = defaultdict(lambda: defaultdict(list))
    order = list(groups.values())
    rng.shuffle(order)
    order.sort(key=lambda g: min(totals[s.target] for s in g))
    for group in order:
        need = Counter(s.target for s in group)
        split = "train"
        if len(group) <= 12:
            for candidate in ("test", "val"):
                if all(have[candidate, c] + n <= want[c][candidate] for c, n in need.items()):
                    split = candidate
                    break
        for s in group:
            if split == "train" and have["train", s.target] >= args.max_per_class * 0.65:
                continue
            have[split, s.target] += 1
            splits[s.target][split].append(s)

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    focus = {c for names in FOCUS.values() for c in names}
    summary: dict[str, dict[str, int]] = {}
    files: Counter[str] = Counter()
    for cls, by_split in sorted(splits.items()):
        summary[cls] = {k: len(by_split[k]) for k in ("train", "val", "test")}
        goal = args.focus_min if cls in focus else args.other_min
        n = len(by_split["train"])
        copies = min(max(n, goal), n * args.max_repeat)
        summary[cls]["train_with_repeats"] = copies
        for split in ("train", "val", "test"):
            d = OUT_DIR / split / cls
            d.mkdir(parents=True)
            items = by_split[split]
            for i in range(copies if split == "train" else len(items)):
                s = items[i % len(items)]
                tag = f"_{s.tag}" if s.tag else ""
                (d / f"{s.source}{tag}_{i:05d}.jpg").write_bytes(s.data)
                files[split] += 1

    report = {"stats": dict(sorted(stats.items())), "splits": summary, "files": dict(files),
              "focus": FOCUS, "args": vars(args)}  # fmt: skip
    (OUT_DIR / "manifest.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
