import os
from pathlib import Path

import cactus
import pytest
from streamlit.testing.v1 import AppTest

from components import photo_panel
from utils.ai.case_context import (
    BODY_SITE_OPTIONS,
    REGION_OPTIONS,
    SYMPTOM_OPTIONS,
    CaseContextDraft,
    _validate_draft,
    browser_extraction_config,
    extract_case_context,
    validate_case_context,
)


def test_extract_case_context_uses_constrained_schema_and_returns_draft(
    monkeypatch,
) -> None:
    monkeypatch.delenv("CACTUS_TELEMETRY", raising=False)
    call = {}

    def extract(text, schema, *, system, strict):
        call.update(text=text, schema=schema, system=system, strict=strict)
        return {
            "body_site": "Face / head",
            "region": "Tennessee",
            "symptoms": ["Pain / tenderness"],
            "onset_duration": "three days",
        }

    monkeypatch.setattr(cactus, "extract", extract)

    draft = extract_case_context("Face, Tennessee, pain for three days.")

    assert draft == CaseContextDraft(
        body_site="Face / head",
        region="Tennessee",
        symptoms=("Pain / tenderness",),
        onset_duration="three days",
    )
    assert call["text"] == "Face, Tennessee, pain for three days."
    assert call["strict"] is False
    assert os.environ["CACTUS_TELEMETRY"] == "0"
    assert call["schema"]["name"] == "extract_case_context"
    parameters = call["schema"]["parameters"]
    assert parameters["additionalProperties"] is False
    assert parameters["properties"]["body_site"]["enum"] == list(BODY_SITE_OPTIONS)
    assert parameters["properties"]["region"]["enum"] == list(REGION_OPTIONS)
    assert parameters["properties"]["symptoms"]["items"]["enum"] == list(
        SYMPTOM_OPTIONS
    )


@pytest.mark.parametrize(
    "values",
    [
        {"region": "Somewhere"},
        {"symptoms": ["An unsupported symptom"]},
        {"onset_date": "three days ago"},
        {"unexpected": "field"},
        {},
    ],
)
def test_validate_draft_rejects_unsupported_or_empty_extractions(values) -> None:
    with pytest.raises(ValueError):
        _validate_draft(values, "Some case details.")


def test_browser_extraction_config_matches_python_validation_schema() -> None:
    config = browser_extraction_config()

    assert config["tool"]["name"] == "extract_case_context"
    parameters = config["tool"]["parameters"]
    assert parameters["additionalProperties"] is False
    assert parameters["properties"]["region"]["enum"] == list(REGION_OPTIONS)
    assert isinstance(config["system"], str)


def test_validate_case_context_accepts_browser_extraction_and_keeps_grounding() -> None:
    draft = validate_case_context(
        {
            "region": "Tennessee",
            "symptoms": ["Pain / tenderness", "Edema (swelling)"],
        },
        "Pain and swelling in Tennessee.",
    )

    assert draft.region == "Tennessee"
    assert draft.symptoms == ("Pain / tenderness", "Edema (swelling)")


def test_validate_draft_discards_ungrounded_symptoms_and_inferred_dates() -> None:
    draft = _validate_draft(
        {
            "body_site": "Face / head",
            "region": "Tennessee",
            "symptoms": [
                "Erythema (redness)",
                "Pain / tenderness",
                "Purulent drainage",
                "Vesicles / blisters",
                "Desquamation (scaling)",
            ],
            "other_symptoms": ["rash", "fever"],
            "onset_date": "2026-12-03",
            "onset_duration": "three days ago",
            "exposure_history": ["gardening", "floodwater"],
        },
        "There is redness on the face and pain; symptoms began three days ago "
        "after gardening in Tennessee. No fever.",
    )

    assert draft.body_site == "Face / head"
    assert draft.region == "Tennessee"
    assert draft.symptoms == ("Erythema (redness)", "Pain / tenderness")
    assert draft.other_symptoms == ()
    assert draft.onset_date is None
    assert draft.onset_duration == "three days ago"
    assert draft.exposure_history == ("gardening",)


def test_validate_draft_does_not_accept_negated_symptoms() -> None:
    with pytest.raises(ValueError, match="No case-context details"):
        _validate_draft(
            {
                "symptoms": [
                    "Erythema (redness)",
                    "Pain / tenderness",
                    "Edema (swelling)",
                ],
            },
            "No redness or pain and no swelling.",
        )


def test_validate_draft_accepts_explicit_calendar_date() -> None:
    draft = _validate_draft(
        {"onset_date": "2026-12-03"},
        "The symptoms started on December 3rd, 2026.",
    )

    assert draft.onset_date == "2026-12-03"


def test_validate_draft_recovers_explicit_details_when_needle_omits_them() -> None:
    draft = _validate_draft(
        {},
        "My arm is itchy and swollen, started about 2 days ago after gardening at home.",
    )

    assert draft.body_site == "Upper extremity / hand"
    assert draft.symptoms == ("Pruritus (itching)", "Edema (swelling)")
    assert draft.onset_duration == "about 2 days ago"
    assert draft.exposure_history == ("gardening",)
    assert draft.location_role == "Home"


def test_validate_draft_rejects_state_and_work_inference_from_feedback_words() -> None:
    draft = _validate_draft(
        {
            "body_site": "Lower extremity / foot",
            "region": "Indiana",
            "location_role": "Work",
        },
        "Skin infection on leg in Tennessee. That didn't work.",
    )

    assert draft.body_site == "Lower extremity / foot"
    assert draft.region == "Tennessee"
    assert draft.location_role is None


def test_validate_draft_prefers_explicit_exposure_from_transcript() -> None:
    draft = _validate_draft(
        {
            "onset_duration": "3 days ago",
            "exposure_history": ["working in the garden"],
        },
        "Symptoms started three days ago after gardening.",
    )

    assert draft.onset_duration == "three days ago"
    assert draft.exposure_history == ("gardening",)


def test_case_intake_reviews_voice_fields_without_overwriting_existing_values(
    monkeypatch,
) -> None:
    latest_event = {
        "eventId": "voice-event-1",
        "kind": "complete",
        "transcript": "Generalized pain in Tennessee.",
    }

    def capture(*_args, **kwargs):
        request_id = kwargs.get("extraction_request_id")
        if request_id:
            latest_event.update({
                "eventId": request_id,
                "kind": "extraction_complete",
                "transcript": "Generalized pain in Tennessee.",
                "extraction": {
                    "body_site": "Generalized",
                    "region": "Tennessee",
                    "symptoms": ["Pain / tenderness"],
                },
            })
        return latest_event

    monkeypatch.setattr(photo_panel, "voice_capture", capture)

    app = AppTest.from_file(
        str(Path(__file__).parents[1] / "streamlit_app.py"), default_timeout=30
    )
    app.session_state["case_body_site"] = "Face / head"
    app.run()

    assert [item.label for item in app.expander].count("Case context (optional)") == 1
    assert not any(
        item.label == "Transcript and extracted fields" for item in app.expander
    )
    assert any(":material/accessibility:" in item.value for item in app.markdown)
    assert not any(checkbox.label.startswith("Apply ") for checkbox in app.checkbox)
    next(
        button for button in app.button if button.label == "Fill empty fields"
    ).click().run()

    assert not app.exception
    assert app.session_state["case_body_site"] == "Face / head"
    assert app.session_state["case_region"] == "Tennessee"
    assert app.session_state["case_symptoms"] == ["Pain / tenderness"]
    assert app.session_state["case_voice_skipped_fields"] == (
        "Body site / area of concern",
    )


def test_voice_component_has_resizable_textarea_and_embedded_mic() -> None:
    component_html = (
        Path(__file__).parents[1] / "components/voice_capture/index.html"
    ).read_text()

    assert "resize: vertical" in component_html
    assert "new ResizeObserver" in component_html
    assert 'id="transcript"' in component_html
    assert 'id="transcription-progress"' in component_html
    assert "Running local AI" in component_html
    assert "setProcessing(true" in component_html
    assert "input.placeholder = active" in component_html
    assert "components/voice_capture/cactus_worker.js" in component_html
    assert "new URL(\"./cactus_worker.js\", document.baseURI)" in component_html
    assert "audioBase64" not in component_html
    assert "args.transcription_result_event_id === pendingTranscriptionEventId" in (
        component_html
    )
    assert "if (transcriptBox.classList.contains" not in component_html
    assert "display: inline-block" in component_html
    assert "animation: spin 0.8s linear infinite" in component_html
    assert 'id="toggle"' in component_html
    assert "position: absolute" in component_html
    assert "!hasPendingEdits" in component_html
    draft_sender = component_html.split("function sendTranscript(kind) {", 1)[1].split(
        "\n      }", 1
    )[0]
    assert "hasPendingEdits = false" not in draft_sender
    assert "if (input.value === nextTranscript) hasPendingEdits = false;" in (
        component_html
    )
    assert "hasPendingEdits = false;" in component_html.split(
        "if (matchingTranscriptionResult) {", 1
    )[1].split("\n        } else if", 1)[0]
    assert "document.activeElement !== input" not in component_html
    app_source = (Path(__file__).parents[1] / "streamlit_app.py").read_text()
    assert 'iframe[title="case_voice_capture"]' in app_source
    assert ":has(.st-key-case_voice_capture)" in app_source


def test_browser_worker_pins_and_verifies_cactus_assets() -> None:
    worker = (
        Path(__file__).parents[1]
        / "components/voice_capture/cactus_worker.js"
    ).read_text()

    assert "Cactus-Compute/cactus/resolve/d5ad8824" in worker
    assert "Cactus-Compute/needle3/resolve/c95d25b4" in worker
    assert "Cactus-Compute/whistle/resolve/88cb00ee" in worker
    assert 'crypto.subtle.digest("SHA-256"' in worker
    assert "caches.open(CACHE_NAME)" in worker
    assert "cactus_transcribe" in worker
    assert "cactus_complete" in worker


def test_pages_installs_requests_for_browser_modules() -> None:
    page = (Path(__file__).parents[1] / "docs/index.html").read_text()

    assert 'requirements: ["networkx", "pyvis", "requests"]' in page


def test_editing_transcript_invalidates_stale_extraction_proposal(monkeypatch) -> None:
    result = {
        "value": {
            "eventId": "voice-event-2",
            "kind": "complete",
            "transcript": "Pain in Tennessee.",
        }
    }

    def capture(*_args, **kwargs):
        request_id = kwargs.get("extraction_request_id")
        if request_id:
            return {
                "eventId": request_id,
                "kind": "extraction_complete",
                "transcript": "Pain in Tennessee.",
                "extraction": {"region": "Tennessee"},
            }
        return result["value"]

    monkeypatch.setattr(photo_panel, "voice_capture", capture)
    app = AppTest.from_file(
        str(Path(__file__).parents[1] / "streamlit_app.py"), default_timeout=30
    ).run()
    assert any(button.label == "Fill empty fields" for button in app.button)

    result["value"] = {
        "eventId": "voice-event-edited",
        "kind": "draft",
        "transcript": "A different case.",
    }
    app.run()

    assert not app.exception
    assert not any(button.label == "Fill empty fields" for button in app.button)
    assert "case_voice_proposal" not in app.session_state


def test_voice_extraction_failure_is_visible_and_transcript_remains_editable(
    monkeypatch,
) -> None:
    def capture(*_args, **kwargs):
        request_id = kwargs.get("extraction_request_id")
        if request_id:
            return {
                "eventId": request_id,
                "kind": "extraction_error",
                "message": "local model unavailable",
            }
        return {
            "eventId": "voice-event-failure",
            "kind": "complete",
            "transcript": "Pain in Tennessee.",
        }

    monkeypatch.setattr(photo_panel, "voice_capture", capture)
    app = AppTest.from_file(
        str(Path(__file__).parents[1] / "streamlit_app.py"), default_timeout=30
    ).run()

    assert not app.exception
    assert any("local model unavailable" in item.value for item in app.error)
    assert app.session_state["case_voice_transcript"] == "Pain in Tennessee."


def test_whistle_failure_requires_explicit_browser_fallback(monkeypatch) -> None:
    modes = []
    voice_event = {
        "eventId": "voice-event-audio-failure",
        "kind": "transcription_error",
        "message": "Whistle unavailable",
    }

    def capture(*_args, **kwargs):
        modes.append(kwargs["transcription_mode"])
        return voice_event

    monkeypatch.setattr(photo_panel, "voice_capture", capture)
    app = AppTest.from_file(
        str(Path(__file__).parents[1] / "streamlit_app.py"), default_timeout=30
    ).run()

    assert not app.exception
    assert any("Whistle unavailable" in item.value for item in app.error)
    fallback = next(
        button
        for button in app.button
        if button.label == "Use browser speech for next recording"
    )
    fallback.click().run()

    assert not app.exception
    assert app.session_state["case_voice_transcription_mode"] == "browser"
    assert modes[-1] == "browser"
    assert any("Browser speech is selected" in item.value for item in app.info)


def test_whistle_audio_event_is_processed_only_once(monkeypatch) -> None:
    voice_event = {
        "eventId": "voice-event-audio-success",
        "kind": "complete",
        "transcript": "Pain in Tennessee.",
    }
    component_transcripts = []
    component_result_event_ids = []

    def capture(transcript, *_args, **_kwargs):
        component_transcripts.append(transcript)
        component_result_event_ids.append(_kwargs.get("transcription_result_event_id"))
        request_id = _kwargs.get("extraction_request_id")
        if request_id:
            return {
                "eventId": request_id,
                "kind": "extraction_complete",
                "transcript": "Pain in Tennessee.",
                "extraction": {"region": "Tennessee"},
            }
        return voice_event

    monkeypatch.setattr(
        photo_panel,
        "voice_capture",
        capture,
    )
    app = AppTest.from_file(
        str(Path(__file__).parents[1] / "streamlit_app.py"), default_timeout=30
    ).run()

    app.run()

    assert not app.exception
    assert app.session_state["case_voice_transcript"] == "Pain in Tennessee."
    assert app.session_state["case_voice_proposal"]["case_region"] == "Tennessee"
    assert component_transcripts[-1] == "Pain in Tennessee."
    assert app.session_state["case_voice_transcription_result_event_id"] == (
        voice_event["eventId"]
    )


def test_capture_error_does_not_cancel_explicit_browser_fallback(monkeypatch) -> None:
    monkeypatch.setattr(
        photo_panel,
        "voice_capture",
        lambda *_args, **_kwargs: {
            "eventId": "voice-event-capture-error",
            "kind": "capture_error",
            "message": "Microphone permission denied.",
        },
    )
    app = AppTest.from_file(
        str(Path(__file__).parents[1] / "streamlit_app.py"), default_timeout=30
    ).run()

    next(
        button
        for button in app.button
        if button.label == "Use browser speech for next recording"
    ).click().run()

    assert not app.exception
    assert app.session_state["case_voice_transcription_mode"] == "browser"
    assert any("Browser speech is selected" in item.value for item in app.info)


def test_browser_photo_result_is_validated_and_reused(monkeypatch) -> None:
    component_calls = []

    def classify(image_base64, request_id, *, key):
        component_calls.append((image_base64, request_id, key))
        return {
            "kind": "classification",
            "requestId": request_id,
            "scores": [0.02, 0.01, 0.03, 0.04, 0.10, 0.02, 0.73, 0.05],
        }

    monkeypatch.setattr(photo_panel, "classify_image_in_browser", classify)
    app = AppTest.from_string(
        "import streamlit as st\n"
        "from components.photo_panel import _browser_photo_classification\n"
        "result, pending = _browser_photo_classification(b'photo')\n"
        "st.write(pending)\n"
    ).run()

    assert not app.exception
    result = app.session_state["browser_photo_result"]
    assert result.suggestions[0].condition == "Tinea / ringworm (fungal)"
    assert app.session_state["browser_photo_result_request_id"]
    assert component_calls[0][0] == "cGhvdG8="
    assert component_calls[0][2] == "browser_photo_classifier"

    app.run()

    assert not app.exception
    assert app.session_state["browser_photo_result"] is result


def test_browser_photo_component_errors_become_unavailable_results(monkeypatch) -> None:
    monkeypatch.setattr(
        photo_panel,
        "classify_image_in_browser",
        lambda _image, request_id, **_kwargs: {
            "kind": "error",
            "requestId": request_id,
            "message": "ONNX runtime unavailable",
        },
    )
    app = AppTest.from_string(
        "import streamlit as st\n"
        "from components.photo_panel import _browser_photo_classification\n"
        "result, pending = _browser_photo_classification(b'photo')\n"
        "st.write(pending)\n"
    ).run()

    assert not app.exception
    result = app.session_state["browser_photo_result"]
    assert result.status.value == "unavailable"
    assert "ONNX runtime unavailable" in result.message
