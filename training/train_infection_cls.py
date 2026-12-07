"""Fine-tune YOLO11s-cls on the skin-infection dataset.

Build the dataset first with ``training/build_infection_dataset.py``, then::

    uv run --group train python training/train_infection_cls.py

One candidate is trained per ``--imgsz`` value. The one with the best *validation*
balanced accuracy (the mean of per-class accuracies, so rare infections count as
much as common ones) is kept, and only that one is scored on the test split.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "infection_cls"
MODELS_DIR = ROOT / "models"
RUN_NAME = "yolo11s_infection_cls"
SKIN = {"1": "light (I-II)", "2": "light (I-II)", "3": "medium (III-IV)",
        "4": "medium (III-IV)", "5": "dark (V-VI)", "6": "dark (V-VI)"}  # fmt: skip


def pick_device() -> str:
    if torch.cuda.is_available():
        return "0"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def evaluate(weights: Path, split: str, imgsz: int, device: str) -> dict:
    """Scores one split overall, per class, per infection group, source and skin type."""
    model = YOLO(str(weights), task="classify")
    focus = json.loads((DATA_DIR / "manifest.json").read_text())["focus"]
    group_of = {c: g for g, names in focus.items() for c in names}
    tables: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    confusions: Counter[str] = Counter()
    files = sorted((DATA_DIR / split).glob("*/*.jpg"))
    for i in range(0, len(files), 64):
        batch = files[i : i + 64]
        results = model.predict([str(p) for p in batch], imgsz=imgsz, device=device, verbose=False)
        for path, res in zip(batch, results, strict=True):
            truth, guess = path.parent.name, model.names[int(res.probs.top1)]
            top5 = {model.names[int(k)] for k in res.probs.top5}
            ft = re.search(r"_ft(\d)_", path.name)
            keys = {
                "all": "all",
                "per_class": truth,
                "per_group": group_of.get(truth, "other"),
                "per_source": path.name.split("_")[0],
            }
            if ft:
                keys["per_skin_type"] = SKIN[ft[1]]
            for table, key in keys.items():
                tables[table][key].update(n=1, top1=guess == truth, top5=truth in top5)
            if guess != truth:
                confusions[f"{truth} -> {guess}"] += 1

    def rates(table: str) -> dict:
        return {
            k: {"top1": round(c["top1"] / c["n"], 3), "images": c["n"]}
            for k, c in sorted(tables[table].items())
        }

    total, per_class = tables["all"]["all"], rates("per_class")
    return {
        "images": total["n"],
        "top1": round(total["top1"] / total["n"], 4),
        "top5": round(total["top5"] / total["n"], 4),
        "balanced_top1": round(sum(v["top1"] for v in per_class.values()) / len(per_class), 4),
        "per_group": rates("per_group"),
        "per_class": per_class,
        "per_source": rates("per_source"),
        "per_skin_type": rates("per_skin_type"),
        "top_confusions": dict(confusions.most_common(15)),
    }


def check_dataset() -> None:
    """File-sync tools have added stray copies here before; refuse to train on those."""
    expected = json.loads((DATA_DIR / "manifest.json").read_text())["files"]
    found = {s: len(list((DATA_DIR / s).glob("*/*.jpg"))) for s in expected}
    if found != expected:
        raise SystemExit(f"Dataset does not match its manifest: {found} != {expected}. Rebuild it.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, nargs="+", default=[224, 320])
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--patience", type=int, default=10)
    args = parser.parse_args()

    check_dataset()
    device = pick_device()
    candidates = {}
    for imgsz in args.imgsz:
        name = f"{RUN_NAME}_{imgsz}"
        YOLO("yolo11s-cls.pt").train(
            data=str(DATA_DIR), epochs=args.epochs, imgsz=imgsz, batch=args.batch,
            patience=args.patience, device=device, project=str(ROOT / "runs"), name=name,
            exist_ok=True, seed=0, workers=4, dropout=0.2, degrees=20, flipud=0.5,
        )  # fmt: skip
        best = ROOT / "runs" / name / "weights" / "best.pt"
        candidates[imgsz] = (best, evaluate(best, "val", imgsz, device))
        print("VAL", imgsz, json.dumps(candidates[imgsz][1]["per_group"]),
              candidates[imgsz][1]["top1"], candidates[imgsz][1]["balanced_top1"], flush=True)  # fmt: skip

    check_dataset()
    imgsz = max(candidates, key=lambda k: candidates[k][1]["balanced_top1"])
    MODELS_DIR.mkdir(exist_ok=True)
    out = MODELS_DIR / f"{RUN_NAME}.pt"
    shutil.copy2(candidates[imgsz][0], out)
    test = evaluate(out, "test", imgsz, device)
    result = {
        "model": out.name,
        "base": "yolo11s-cls.pt",
        "imgsz": imgsz,
        "classes": YOLO(str(out)).names,
        "test_top1": test["top1"],
        "test_top5": test["top5"],
        "test": test,
        "val_balanced_top1": {str(k): v[1]["balanced_top1"] for k, v in candidates.items()},
        "train_args": vars(args) | {"device": device},
    }
    (MODELS_DIR / f"{RUN_NAME}_metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
