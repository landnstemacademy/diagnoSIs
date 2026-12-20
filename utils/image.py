"""Skin-infection photo classification (YOLO11s-cls).

``classify`` never returns a single hard label. It returns ranked
suggestions with confidences plus an always-present *uncertain /
unsupported* option. If the model or its runtime (``ultralytics``) is
missing, as in the in-browser stlite demo, it returns an *unavailable*
result instead of raising, so the app keeps running.
"""

from __future__ import annotations

import io
import json
import logging
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING

from utils.models import EvidenceState, FetchStatus

if TYPE_CHECKING:
    from PIL import Image

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_PATH = MODELS_DIR / "yolo11s_infection_cls.pt"
METRICS_PATH = MODELS_DIR / "yolo11s_infection_cls_metrics.json"
IMAGE_SIZE = 224
TOP_K = 3

# Below this top-1 confidence, or with a smaller gap to the runner-up, the
# uncertain option is ranked first.
MIN_CONFIDENCE = 0.60
MIN_MARGIN = 0.20

UNCERTAIN_LABEL = "Uncertain / not a supported condition"

CONDITION_NAMES: dict[str, str] = {
    "cellulitis_impetigo": "Cellulitis / impetigo (bacterial)",
    "chickenpox": "Chickenpox (viral)",
    "cutaneous_larva_migrans": "Cutaneous larva migrans (parasitic)",
    "herpes_hpv": "Herpes / HPV (viral)",
    "nail_fungus": "Nail fungus (fungal)",
    "shingles": "Shingles (viral)",
    "tinea_ringworm": "Tinea / ringworm (fungal)",
    "warts_molluscum": "Warts / molluscum (viral)",
}

CONDITION_GRAPH_TERMS: dict[str, tuple[str, ...]] = {
    "cellulitis_impetigo": ("Cellulitis", "Impetigo"),
    "chickenpox": ("Chickenpox", "Varicella"),
    "cutaneous_larva_migrans": ("Cutaneous Larva Migrans", "Creeping Eruption"),
    "herpes_hpv": ("Herpes simplex", "Human papillomavirus"),
    "nail_fungus": ("Nail fungus", "Onychomycosis"),
    "shingles": ("Shingles", "Herpes zoster"),
    "tinea_ringworm": ("Tinea Corporis", "Ringworm", "Dermatophytosis"),
    "warts_molluscum": ("Cutaneous warts", "Molluscum contagiosum"),
}


def condition_graph_terms(condition_label: str) -> tuple[str, ...]:
    """Return canonical graph search terms for a classifier suggestion."""
    for model_label, display_name in CONDITION_NAMES.items():
        if display_name == condition_label:
            return CONDITION_GRAPH_TERMS[model_label]
    return (condition_label,)


@dataclass(frozen=True, slots=True)
class Suggestion:
    """One ranked condition suggestion."""

    condition: str
    confidence: float | None
    evidence_state: EvidenceState
    model_version: str
    is_uncertain: bool = False


@dataclass(frozen=True, slots=True)
class ClassificationResult:
    """Outcome of classifying one photo."""

    status: FetchStatus
    suggestions: tuple[Suggestion, ...] = ()
    message: str | None = None
    model_version: str | None = None
    low_confidence: bool = False
    is_manual_test: bool = False


def strip_exif(image: Image.Image) -> Image.Image:
    """Returns a pixel-only RGB copy, dropping EXIF and other metadata."""
    from PIL import Image, ImageOps

    oriented = ImageOps.exif_transpose(image).convert("RGB")
    clean = Image.new("RGB", oriented.size)
    clean.paste(oriented)
    logger.info("Stripped image metadata before inference")  # never log image bytes
    return clean


def load_image(data: bytes) -> Image.Image:
    """Decodes uploaded bytes and strips metadata."""
    from PIL import Image

    return strip_exif(Image.open(io.BytesIO(data)))


def model_version() -> str:
    try:
        metrics = json.loads(METRICS_PATH.read_text())
        return f"{MODEL_PATH.stem} (test top-1 {metrics['test_top1']:.1%})"
    except OSError, KeyError, ValueError:
        return MODEL_PATH.stem


def is_browser_runtime() -> bool:
    """Whether the app is running in stlite's browser-hosted Python runtime."""
    return sys.platform == "emscripten"


@lru_cache(maxsize=1)
def _load_model():
    import os

    # macOS sandbox blocks writes to standard Application Support directory.
    os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")
    from ultralytics import YOLO

    return YOLO(str(MODEL_PATH), task="classify")


def model_status() -> tuple[bool, str | None]:
    """Says whether classification can run here, and why not if it can't."""
    if is_browser_runtime():
        return True, None
    if not MODEL_PATH.exists():
        return False, "Classification unavailable: model weights are not installed."
    if find_spec("ultralytics") is None:
        return False, (
            "Classification unavailable in this environment "
            "(the in-browser demo can't run the model). Run the app locally."
        )
    return True, None


def classification_from_probabilities(
    probabilities: Sequence[float],
    class_names: Sequence[str] | None = None,
    *,
    version: str | None = None,
) -> ClassificationResult:
    """Build standard ranked suggestions from classifier probabilities."""
    names = tuple(class_names or CONDITION_NAMES)
    if len(probabilities) != len(names) or len(names) != len(CONDITION_NAMES):
        raise ValueError("Classifier returned an unexpected number of scores.")
    try:
        scores = tuple(float(score) for score in probabilities)
    except (TypeError, ValueError) as error:
        raise ValueError("Classifier returned invalid scores.") from error
    if any(not math.isfinite(score) or score < 0 or score > 1 for score in scores):
        raise ValueError("Classifier returned invalid scores.")

    ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)[:TOP_K]
    top1 = ranked[0][1]
    margin = top1 - (ranked[1][1] if len(ranked) > 1 else 0.0)
    low_confidence = top1 < MIN_CONFIDENCE or margin < MIN_MARGIN
    model_version_name = version or model_version()
    suggestions = [
        Suggestion(
            condition=CONDITION_NAMES.get(names[index], names[index]),
            confidence=round(score, 4),
            evidence_state=EvidenceState.HYPOTHESIS,
            model_version=model_version_name,
        )
        for index, score in ranked
    ]
    uncertain = Suggestion(
        condition=UNCERTAIN_LABEL,
        confidence=None,
        evidence_state=EvidenceState.HYPOTHESIS,
        model_version=model_version_name,
        is_uncertain=True,
    )
    if low_confidence:
        suggestions.insert(0, uncertain)
    else:
        suggestions.append(uncertain)
    return ClassificationResult(
        FetchStatus.OK,
        tuple(suggestions),
        model_version=model_version_name,
        low_confidence=low_confidence,
    )


def classify(image: Image.Image) -> ClassificationResult:
    """Ranks supported skin-infection conditions for one photo."""
    available, reason = model_status()
    if not available:
        return ClassificationResult(FetchStatus.UNAVAILABLE, message=reason)

    version = model_version()
    try:
        result = _load_model().predict(
            strip_exif(image), imgsz=IMAGE_SIZE, verbose=False
        )[0]
    except Exception:
        logger.exception("Classification failed")
        return ClassificationResult(
            FetchStatus.UNAVAILABLE,
            message="Classification failed for this image.",
            model_version=version,
        )

    probabilities = result.probs.data.tolist()
    class_names = [result.names[index] for index in range(len(probabilities))]
    return classification_from_probabilities(
        probabilities, class_names, version=version
    )
