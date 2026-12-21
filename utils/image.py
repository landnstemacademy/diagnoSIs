"""Skin-infection photo classification (YOLO11s-cls + YOLO11m-cls).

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
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from utils.models import EvidenceState, FetchStatus

if TYPE_CHECKING:
    from PIL import Image

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_PATH = MODELS_DIR / "yolo11s_infection_cls.pt"
# Optional second model; its answers are averaged with the first.
SECOND_MODEL_PATH = MODELS_DIR / "yolo11m_infection_cls.pt"
METRICS_PATH = MODELS_DIR / "yolo11s_infection_cls_metrics.json"
DEFAULT_IMAGE_SIZE = 224
TOP_K = 3

# Below this top-1 confidence, or with a smaller gap to the runner-up, the
# uncertain option is ranked first.
MIN_CONFIDENCE = 0.60
MIN_MARGIN = 0.20

UNCERTAIN_LABEL = "Uncertain / not a supported condition"

CONDITION_NAMES: dict[str, str] = {
    # Viral
    "chickenpox": "Chickenpox (viral)",
    "shingles": "Shingles (viral)",
    "herpes_simplex": "Herpes simplex (viral)",
    "warts": "Warts / HPV (viral)",
    "molluscum": "Molluscum contagiosum (viral)",
    "mpox": "Mpox (viral)",
    "measles": "Measles (viral)",
    "cowpox": "Cowpox (viral)",
    "hand_foot_mouth": "Hand, foot and mouth disease (viral)",
    "viral_exanthem": "Viral rash, other (viral)",
    # Parasites, infestations and bites
    "scabies": "Scabies (mites)",
    "lice": "Lice (infestation)",
    "tungiasis": "Tungiasis (sand flea)",
    "myiasis": "Myiasis (fly larvae)",
    "larva_migrans_nematode": "Larva migrans / nematode (worm)",
    "tick_bite": "Tick or tick bite",
    "insect_bite": "Insect or insect bite",
    # Bacterial
    "lyme_disease": "Lyme disease (tick-borne bacteria)",
    "cellulitis_impetigo": "Cellulitis / impetigo (bacterial)",
    "folliculitis": "Folliculitis (bacterial or fungal)",
    "paronychia": "Paronychia (nail-fold infection)",
    # Fungal
    "tinea_ringworm": "Tinea / ringworm (fungal)",
    "tinea_versicolor": "Tinea versicolor (fungal)",
    "candidiasis": "Candidiasis (yeast)",
    "nail_fungus": "Nail fungus (fungal)",
    # Look-alike classes that are not infections
    "nail_other": "Nail problem, not an infection",
    "healthy_skin": "Healthy skin (no infection seen)",
    "scar": "Scar, not an infection",
}

# The first term is used as the graph search query, so every label needs one.
CONDITION_GRAPH_TERMS: dict[str, tuple[str, ...]] = {
    "chickenpox": ("Chickenpox", "Varicella"),
    "shingles": ("Shingles", "Herpes zoster"),
    "herpes_simplex": ("Herpes simplex",),
    "warts": ("Cutaneous warts", "Human papillomavirus"),
    "molluscum": ("Molluscum contagiosum",),
    "mpox": ("Mpox",),
    "measles": ("Measles",),
    "cowpox": ("Cowpox",),
    "hand_foot_mouth": ("Hand, foot and mouth disease",),
    "viral_exanthem": ("Viral exanthem",),
    "scabies": ("Scabies Infestation", "Sarcoptes scabiei"),
    "lice": ("Pediculosis",),
    "tungiasis": ("Tungiasis",),
    "myiasis": ("Myiasis",),
    "larva_migrans_nematode": ("Cutaneous Larva Migrans", "Creeping Eruption"),
    "tick_bite": ("Tick bite",),
    "insect_bite": ("Insect bite",),
    "lyme_disease": ("Erythema Migrans", "Borrelia burgdorferi"),
    "cellulitis_impetigo": ("Cellulitis", "Impetigo"),
    "folliculitis": ("Folliculitis",),
    "paronychia": ("Paronychia",),
    "tinea_ringworm": ("Tinea Corporis", "Ringworm", "Dermatophytosis"),
    "tinea_versicolor": ("Tinea versicolor",),
    "candidiasis": ("Cutaneous candidiasis", "Candida albicans"),
    "nail_fungus": ("Nail fungus", "Onychomycosis"),
    "nail_other": ("Nail disease",),
    "healthy_skin": ("Healthy skin",),
    "scar": ("Scar",),
}

# Labels the knowledge graph has no node for yet. Remove each one as it is added.
CONDITIONS_MISSING_FROM_GRAPH = frozenset(
    {
        "mpox",
        "measles",
        "cowpox",
        "hand_foot_mouth",
        "viral_exanthem",
        "lice",
        "tungiasis",
        "myiasis",
        "tick_bite",
        "insect_bite",
        "paronychia",
        "tinea_versicolor",
        "nail_other",
        "healthy_skin",
        "scar",
    }
)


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
    except (OSError, KeyError, ValueError):
        return MODEL_PATH.stem


def model_image_size() -> int:
    """Input size the installed model was trained at (from its metrics file)."""
    try:
        return int(json.loads(METRICS_PATH.read_text())["imgsz"])
    except (OSError, KeyError, ValueError):
        return DEFAULT_IMAGE_SIZE


def model_class_count() -> int:
    """How many conditions the installed model knows (from its metrics file)."""
    try:
        return len(json.loads(METRICS_PATH.read_text())["classes"])
    except (OSError, KeyError, ValueError):
        return len(CONDITION_NAMES)


@lru_cache(maxsize=1)
def _load_models():
    import os

    # macOS sandbox blocks writes to standard Application Support directory.
    os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")
    from ultralytics import YOLO

    paths = (MODEL_PATH, SECOND_MODEL_PATH) if SECOND_MODEL_PATH.exists() else (MODEL_PATH,)
    return tuple(YOLO(str(p), task="classify") for p in paths)


def model_status() -> tuple[bool, str | None]:
    """Says whether classification can run here, and why not if it can't."""
    if not MODEL_PATH.exists():
        return False, "Classification unavailable: model weights are not installed."
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        return False, (
            "Classification unavailable in this environment "
            "(the in-browser demo can't run the model). Run the app locally."
        )
    return True, None


def classify(image: Image.Image) -> ClassificationResult:
    """Ranks supported skin-infection conditions for one photo."""
    available, reason = model_status()
    if not available:
        return ClassificationResult(FetchStatus.UNAVAILABLE, message=reason)

    from PIL import ImageOps

    version = model_version()
    clean = strip_exif(image)
    try:
        # Each model also sees the mirror image; all answers are averaged.
        results = [
            r
            for model in _load_models()
            for r in model.predict(
                [clean, ImageOps.mirror(clean)], imgsz=model_image_size(), verbose=False
            )
        ]
    except Exception:
        logger.exception("Classification failed")
        return ClassificationResult(
            FetchStatus.UNAVAILABLE,
            message="Classification failed for this image.",
            model_version=version,
        )

    names = results[0].names
    probs = [sum(col) / len(results) for col in zip(*(r.probs.data.tolist() for r in results))]
    ranked = sorted(enumerate(probs), key=lambda p: p[1], reverse=True)[:TOP_K]
    top1 = ranked[0][1]
    margin = top1 - (ranked[1][1] if len(ranked) > 1 else 0.0)
    low_confidence = top1 < MIN_CONFIDENCE or margin < MIN_MARGIN

    suggestions = [
        Suggestion(
            condition=CONDITION_NAMES.get(names[i], names[i]),
            confidence=round(p, 4),
            evidence_state=EvidenceState.HYPOTHESIS,
            model_version=version,
        )
        for i, p in ranked
    ]
    uncertain = Suggestion(
        condition=UNCERTAIN_LABEL,
        confidence=None,
        evidence_state=EvidenceState.HYPOTHESIS,
        model_version=version,
        is_uncertain=True,
    )
    if low_confidence:
        suggestions.insert(0, uncertain)
    else:
        suggestions.append(uncertain)

    return ClassificationResult(
        FetchStatus.OK,
        tuple(suggestions),
        model_version=version,
        low_confidence=low_confidence,
    )
