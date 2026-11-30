"""Reports test accuracy per class and per Fitzpatrick skin type.

Skin type is only known for Fitzpatrick17k images (file names with ``_ft1`` to
``_ft6``). Types are grouped as light (1-2), medium (3-4) and dark (5-6).
Results are merged into ``models/yolo11s_infection_cls_metrics.json``.

Usage::

    uv run --group train python training/eval_by_class_and_skin_type.py
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = ROOT / "data" / "infection_cls" / "test"
MODEL = ROOT / "models" / "yolo11s_infection_cls.pt"
METRICS = ROOT / "models" / "yolo11s_infection_cls_metrics.json"
SKIN_GROUPS = {
    1: "light (I-II)",
    2: "light (I-II)",
    3: "medium (III-IV)",
    4: "medium (III-IV)",
    5: "dark (V-VI)",
    6: "dark (V-VI)",
}


def main() -> None:
    model = YOLO(str(MODEL), task="classify")
    names = model.names
    per_class: dict[str, Counter[str]] = {}
    per_skin: dict[str, Counter[str]] = {}
    files = sorted(TEST_DIR.glob("*/*.jpg"))
    for start in range(0, len(files), 64):
        batch = files[start : start + 64]
        for path, res in zip(
            batch, model.predict([str(p) for p in batch], imgsz=224, verbose=False)
        ):
            truth = path.parent.name
            hit = names[int(res.probs.top1)] == truth
            per_class.setdefault(truth, Counter())["n"] += 1
            per_class[truth]["ok"] += hit
            m = re.search(r"_ft(\d)_", path.name)
            if m:
                g = SKIN_GROUPS[int(m.group(1))]
                per_skin.setdefault(g, Counter())["n"] += 1
                per_skin[g]["ok"] += hit

    def table(d: dict[str, Counter[str]]) -> dict[str, dict[str, float]]:
        return {
            k: {"accuracy": round(v["ok"] / v["n"], 3), "test_images": v["n"]}
            for k, v in sorted(d.items())
        }

    out = {
        "per_class_test_accuracy": table(per_class),
        "fitzpatrick_skin_type_accuracy": table(per_skin),
    }
    metrics = json.loads(METRICS.read_text())
    METRICS.write_text(json.dumps(metrics | out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
