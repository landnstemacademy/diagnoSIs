"""Fine-tune YOLO11s-cls on the skin-infection dataset.

Build the dataset first with ``training/build_infection_dataset.py``, then::

    uv run --group train python training/train_infection_cls.py

The best checkpoint is copied to ``models/yolo11s_infection_cls.pt`` and the
held-out test metrics to ``models/yolo11s_infection_cls_metrics.json``.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "infection_cls"
MODELS_DIR = ROOT / "models"
RUN_NAME = "yolo11s_infection_cls"


def pick_device() -> str:
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--patience", type=int, default=10)
    args = parser.parse_args()

    device = pick_device()
    model = YOLO("yolo11s-cls.pt")  # ImageNet-pretrained; fine-tune, don't train from scratch
    model.train(
        data=str(DATA_DIR),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=device,
        project=str(ROOT / "runs"),
        name=RUN_NAME,
        exist_ok=True,
        seed=0,
        workers=4,
        plots=True,
    )

    best = ROOT / "runs" / RUN_NAME / "weights" / "best.pt"
    MODELS_DIR.mkdir(exist_ok=True)
    out = MODELS_DIR / f"{RUN_NAME}.pt"
    shutil.copy2(best, out)

    # Evaluate on the held-out test split (never seen during training or model selection).
    test_metrics = YOLO(str(out)).val(
        data=str(DATA_DIR), split="test", imgsz=args.imgsz, device=device, plots=True,
        project=str(ROOT / "runs"), name=f"{RUN_NAME}_test", exist_ok=True,
    )
    result = {
        "model": out.name,
        "base": "yolo11s-cls.pt",
        "classes": YOLO(str(out)).names,
        "test_top1": round(float(test_metrics.top1), 4),
        "test_top5": round(float(test_metrics.top5), 4),
        "train_args": vars(args) | {"device": device},
    }
    (MODELS_DIR / f"{RUN_NAME}_metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
