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
    extract_case_context,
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
    monkeypatch.setattr(
        photo_panel,
        "voice_capture",
        lambda *_args, **_kwargs: {
            "eventId": "voice-event-1",
            "kind": "complete",
            "transcript": "Pain in Tennessee.",
        },
    )
    monkeypatch.setattr(
        photo_panel,
        "extract_case_context",
        lambda _transcript: CaseContextDraft(
            body_site="Generalized",
            region="Tennessee",
            symptoms=("Pain / tenderness",),
        ),
    )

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
    assert "Transcribing with Whistle" in component_html
    assert "setTranscribing(true)" in component_html
    assert "input.placeholder = active" in component_html
    assert "args.transcription_result_event_id === pendingTranscriptionEventId" in (
        component_html
    )
    assert "if (transcriptBox.classList.contains" not in component_html
    assert "display: inline-block" in component_html
    assert "animation: spin 0.8s linear infinite" in component_html
    assert 'id="toggle"' in component_html
    assert "position: absolute" in component_html
    assert "!hasPendingEdits" in component_html
    assert "document.activeElement !== input" not in component_html
    app_source = (Path(__file__).parents[1] / "streamlit_app.py").read_text()
    assert 'iframe[title="case_voice_capture"]' in app_source
    assert ":has(.st-key-case_voice_capture)" in app_source


def test_editing_transcript_invalidates_stale_extraction_proposal(monkeypatch) -> None:
    monkeypatch.setattr(
        photo_panel,
        "voice_capture",
        lambda *_args, **_kwargs: result["value"],
    )
    monkeypatch.setattr(
        photo_panel,
        "extract_case_context",
        lambda _transcript: CaseContextDraft(region="Tennessee"),
    )
    result = {
        "value": {
            "eventId": "voice-event-2",
            "kind": "complete",
            "transcript": "Pain in Tennessee.",
        }
    }
    app = AppTest.from_file(
        str(Path(__file__).parents[1] / "streamlit_app.py"), default_timeout=30
    ).run()
    assert any(button.label == "Fill empty fields" for button in app.button)

    result["value"] = {
        "eventId": None,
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
    monkeypatch.setattr(
        photo_panel,
        "voice_capture",
        lambda *_args, **_kwargs: {
            "eventId": "voice-event-failure",
            "kind": "complete",
            "transcript": "Pain in Tennessee.",
        },
    )

    def fail_extraction(_transcript):
        raise RuntimeError("local model unavailable")

    monkeypatch.setattr(photo_panel, "extract_case_context", fail_extraction)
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
        "kind": "audio",
        "audioBase64": "encoded-audio",
    }

    def capture(*_args, **kwargs):
        modes.append(kwargs["transcription_mode"])
        return voice_event

    def fail_transcription(_audio):
        raise RuntimeError("Whistle unavailable")

    monkeypatch.setattr(photo_panel, "voice_capture", capture)
    monkeypatch.setattr(photo_panel, "transcribe_case_audio", fail_transcription)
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
        "kind": "audio",
        "audioBase64": "encoded-audio",
    }
    calls = []
    component_transcripts = []
    component_result_event_ids = []

    def capture(transcript, *_args, **_kwargs):
        component_transcripts.append(transcript)
        component_result_event_ids.append(_kwargs.get("transcription_result_event_id"))
        return voice_event

    monkeypatch.setattr(
        photo_panel,
        "voice_capture",
        capture,
    )
    monkeypatch.setattr(
        photo_panel,
        "transcribe_case_audio",
        lambda audio: calls.append(audio) or "Pain in Tennessee.",
    )
    monkeypatch.setattr(
        photo_panel,
        "extract_case_context",
        lambda _transcript: CaseContextDraft(region="Tennessee"),
    )
    app = AppTest.from_file(
        str(Path(__file__).parents[1] / "streamlit_app.py"), default_timeout=30
    ).run()

    app.run()

    assert not app.exception
    assert calls == ["encoded-audio"]
    assert app.session_state["case_voice_transcript"] == "Pain in Tennessee."
    assert app.session_state["case_voice_proposal"]["case_region"] == "Tennessee"
    assert component_transcripts[-1] == "Pain in Tennessee."
    assert component_result_event_ids[-1] == voice_event["eventId"]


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
