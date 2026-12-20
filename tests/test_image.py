"""Tests for skin infection image classification."""

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from utils.image import (
    UNCERTAIN_LABEL,
    Suggestion,
    classification_from_probabilities,
    classify,
    load_image,
    model_status,
    model_version,
    strip_exif,
)
from utils.models import EvidenceState, FetchStatus


def _create_test_image_bytes(
    color: str = "red", size: tuple[int, int] = (100, 100)
) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_strip_exif_returns_clean_rgb_image():
    raw_img = Image.new("RGBA", (80, 80), color=(255, 0, 0, 128))
    clean = strip_exif(raw_img)
    assert clean.mode == "RGB"
    assert clean.size == (80, 80)


def test_load_image_from_bytes():
    raw_bytes = _create_test_image_bytes()
    loaded = load_image(raw_bytes)
    assert loaded.mode == "RGB"
    assert loaded.size == (100, 100)


def test_model_version_fallback_when_metrics_missing(tmp_path: Path):
    with patch("utils.image.METRICS_PATH", tmp_path / "nonexistent.json"):
        version = model_version()
        assert "yolo11s_infection_cls" in version


def test_model_status_available():
    available, reason = model_status()
    assert available is True
    assert reason is None


def test_model_status_missing_weights():
    with patch("utils.image.MODEL_PATH", Path("/tmp/nonexistent_model.pt")):
        available, reason = model_status()
        assert available is False
        assert "not installed" in (reason or "")


def test_model_status_checks_runtime_without_importing_it():
    with (
        patch("utils.image.find_spec", return_value=object()),
        patch(
            "builtins.__import__", side_effect=AssertionError("unexpected import")
        ) as importer,
    ):
        available, reason = model_status()

    assert available is True
    assert reason is None
    importer.assert_not_called()


def test_model_status_missing_runtime():
    with patch("utils.image.find_spec", return_value=None):
        available, reason = model_status()

    assert available is False
    assert "can't run the model" in (reason or "")


def test_model_status_uses_browser_classifier_in_emscripten(monkeypatch):
    monkeypatch.setattr("utils.image.is_browser_runtime", lambda: True)
    monkeypatch.setattr("utils.image.MODEL_PATH", Path("/missing/model.pt"))

    available, reason = model_status()

    assert available is True
    assert reason is None


def test_classification_from_probabilities_preserves_ranked_result_rules():
    scores = [0.02, 0.01, 0.03, 0.04, 0.10, 0.02, 0.73, 0.05]

    result = classification_from_probabilities(scores, version="test model")

    assert result.status is FetchStatus.OK
    assert result.low_confidence is False
    assert result.suggestions[0].condition == "Tinea / ringworm (fungal)"
    assert result.suggestions[-1].is_uncertain is True
    assert result.suggestions[0].model_version == "test model"


def test_classification_from_probabilities_ranks_uncertain_first_for_close_scores():
    result = classification_from_probabilities(
        [0.13, 0.12, 0.11, 0.10, 0.14, 0.15, 0.16, 0.09]
    )

    assert result.low_confidence is True
    assert result.suggestions[0].condition == UNCERTAIN_LABEL
    assert result.suggestions[0].is_uncertain is True


@pytest.mark.parametrize(
    "scores",
    [
        [0.5] * 7,
        [0.5] * 7 + [float("nan")],
        [0.5] * 7 + [1.1],
    ],
)
def test_classification_from_probabilities_rejects_invalid_scores(scores):
    with pytest.raises(ValueError):
        classification_from_probabilities(scores)


def test_classify_live_model_on_synthetic_image():
    img = Image.new("RGB", (224, 224), color="blue")
    result = classify(img)

    assert result.status is FetchStatus.OK
    assert len(result.suggestions) == 4
    assert any(s.is_uncertain for s in result.suggestions)
    assert all(isinstance(s, Suggestion) for s in result.suggestions)
    assert all(s.evidence_state == EvidenceState.HYPOTHESIS for s in result.suggestions)


def test_classify_low_confidence_ranks_uncertain_first():
    mock_box = MagicMock()
    mock_box.probs.data.tolist.return_value = [0.15] * 8
    mock_box.names = {i: f"cls_{i}" for i in range(8)}

    mock_model = MagicMock()
    mock_model.predict.return_value = [mock_box]

    with patch("utils.image._load_model", return_value=mock_model):
        img = Image.new("RGB", (224, 224), color="gray")
        result = classify(img)

        assert result.low_confidence is True
        assert result.suggestions[0].condition == UNCERTAIN_LABEL
