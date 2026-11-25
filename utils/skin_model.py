"""Skin infection classifier: train it, test it, export it, or check a photo.

Folder layout (everything sits next to this file):
    skin_model.py
    skin_infection_yolo11s_cls.pt      <- the trained model
    dataset/train/<class>/*.jpg        <- only needed to train or test
    dataset/val/<class>/*.jpg
    dataset/test/<class>/*.jpg

Commands:
    python skin_model.py predict photo.jpg   # best guesses for one photo
    python skin_model.py test                # accuracy on the test photos
    python skin_model.py export              # save an ONNX copy for apps
    python skin_model.py train               # train a new model (many hours)
"""

import shutil
import sys
from pathlib import Path

import torch

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
DATASET = HERE / "dataset"
MODEL = HERE / "skin_infection_yolo11s_cls.pt"
DEVICE = "0" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
UNSURE_BELOW = 0.5  # a best guess under 50% is reported as "not sure"
URGENT = {"cellulitis", "herpes_zoster"}  # can get serious quickly
DISCLAIMER = "This is a school project, not a medical diagnosis. If you are worried about your skin, see a doctor."


def need(path, what):
    if not path.exists():
        sys.exit(f"ERROR: {what} not found at {path}")


def train():
    for split in ("train", "val"):
        need(DATASET / split, f"dataset/{split}/<class>/ folders")
    model = YOLO("yolo11s-cls.pt")  # starts from a model pretrained on everyday photos
    model.train(data=str(DATASET), epochs=100, imgsz=224, batch=32, device=DEVICE)
    shutil.copy(model.trainer.best, MODEL)
    print(f"Saved the trained model to {MODEL}")


def test():
    need(MODEL, "trained model")
    need(DATASET / "test", "dataset/test/<class>/ folders")
    metrics = YOLO(MODEL).val(data=str(DATASET), split="test", imgsz=224, device=DEVICE)
    print(f"Test accuracy: top-1 {metrics.top1:.1%}, top-5 {metrics.top5:.1%}")


def export():
    need(MODEL, "trained model")
    print(f"Saved {YOLO(MODEL).export(format='onnx', imgsz=224)}")


def predict(photo):
    need(MODEL, "trained model")
    need(Path(photo), "photo")
    model = YOLO(MODEL)
    probs = model.predict(photo, imgsz=224, device=DEVICE, verbose=False)[0].probs
    top, conf = model.names[probs.top1], float(probs.top1conf)
    if conf < UNSURE_BELOW:
        print(f"Not sure. Best guess: {top} ({conf:.0%}). Try a clearer, closer photo in good light.")
    else:
        print(f"Best guess: {top} ({conf:.0%})")
    if top in URGENT:
        print(f"{top} can get worse quickly, so see a doctor soon.")
    print("Top 5:")
    for i in probs.top5:
        print(f"  {model.names[i]:25} {float(probs.data[i]):.0%}")
    print(DISCLAIMER)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "predict" and len(sys.argv) == 3:
        predict(sys.argv[2])
    elif command in {"train", "test", "export"}:
        {"train": train, "test": test, "export": export}[command]()
    else:
        sys.exit(__doc__)
