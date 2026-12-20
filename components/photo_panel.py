"""Case intake, optional skin-photo suggestions, and sourced evidence review."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import date
from uuid import uuid4

import streamlit as st
from pyvis.network import Network

from components.browser_image_classifier import classify_image_in_browser
from components.graph_component import graph_component
from components.voice_capture import voice_capture
from utils.ai.case_context import (
    BODY_SITE_OPTIONS,
    LOCATION_ROLE_OPTIONS,
    REGION_OPTIONS,
    SYMPTOM_OPTIONS,
    CaseContextDraft,
    browser_extraction_config,
    validate_case_context,
)
from utils.api.wikimedia_commons import CommonsImage
from utils.case_pipeline import (
    CaseAnalysisResult,
    CaseAnalysisService,
    CaseContext,
    CaseEvidenceMatch,
    SourceResult,
)
from utils.image import (
    CONDITION_NAMES,
    UNCERTAIN_LABEL,
    ClassificationResult,
    classification_from_probabilities,
    condition_graph_terms,
    is_browser_runtime,
    load_image,
    model_status,
    model_version,
)
from utils.models import FetchStatus
from utils.text import plain_text

_RESULT_KEY = "case_analysis_result"
_IMAGE_TYPES = ["jpg", "jpeg", "png", "webp"]
_VOICE_FIELD_LABELS = {
    "case_body_site": "Body site / area of concern",
    "case_region": "Relevant state / region",
    "case_location_role": "Location role",
    "case_symptoms": "Symptoms",
    "case_other_symptoms": "Other symptoms",
    "case_onset_date": "Symptom onset date",
    "case_onset": "Onset / duration",
    "case_exposure": "Relevant exposure history",
    "case_clinician_findings": "Clinician-entered findings",
}
_VOICE_FIELD_ICONS = {
    "case_body_site": "accessibility",
    "case_region": "location_on",
    "case_location_role": "work",
    "case_symptoms": "medical_services",
    "case_other_symptoms": "notes",
    "case_onset_date": "calendar_month",
    "case_onset": "schedule",
    "case_exposure": "science",
    "case_clinician_findings": "clinical_notes",
}
_CASE_GRAPH_SCRIPT = """
network.once("stabilized", function () {
  network.setOptions({ physics: { enabled: false } });
  network.fit({ animation: false });
});
network.on("selectEdge", function (params) {
  if (!params.edges || params.edges.length === 0) return;
  const selectedEdge = edges.get(params.edges[0]);
  if (!selectedEdge) return;
  window.parent.postMessage(
    { type: "graph:edge-click", edgeId: String(selectedEdge.id) },
    "*"
  );
});
network.on("selectNode", function (params) {
  if (!params.nodes || params.nodes.length === 0) return;
  window.parent.postMessage(
    { type: "graph:node-click", nodeId: String(params.nodes[0]) },
    "*"
  );
});
"""
_ENVIRONMENTAL_FACTOR_LABELS = {
    "extreme_heat": "Extreme ambient heat",
    "high_humidity": "High relative humidity",
}
_CLIMATE_FEATURES = (
    ("heat", re.compile(r"\b(?:heat|hot|warm|temperature)\b")),
    ("humidity", re.compile(r"\b(?:humid|humidity|moist|wet)\b")),
    ("cold", re.compile(r"\b(?:cold|winter|chill)\b")),
    ("dry", re.compile(r"\b(?:dry|drought|arid)\b")),
)
_CASE_GRAPH_CSS = """
html,
body {
  width: 100%;
  height: 100%;
  margin: 0 !important;
  padding: 0 !important;
  overflow: hidden;
  background: #2a2a2a !important;
}
.card,
.card-body,
#mynetwork {
  margin: 0 !important;
  padding: 0 !important;
  border: 0 !important;
  box-shadow: none !important;
  background: #2a2a2a !important;
}
.card > center {
  display: none !important;
}
#mynetwork {
  float: none !important;
}
"""


@dataclass(frozen=True, slots=True)
class RegionalContextItem:
    node_id: str
    label: str
    details: str
    environmental_factor_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RegionalClimateSimilarity:
    edge_id: str
    climate_node_id: str
    climate_label: str
    matched_features: tuple[str, ...]
    regional_factors: tuple[str, ...]


def _case_signature(
    context: CaseContext,
    image_bytes: bytes | None,
    manual_test_condition: str | None,
) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps(asdict(context), sort_keys=True).encode())
    if image_bytes:
        digest.update(hashlib.sha256(image_bytes).digest())
    digest.update(json.dumps(manual_test_condition).encode())
    return digest.hexdigest()


def _clear_map_graph_focus() -> None:
    for key in (
        "map_graph_map_focus_node",
        "map_graph_focus_node",
        "map_graph_focus_context",
    ):
        st.session_state.pop(key, None)


def _format_source_status(source: SourceResult) -> str:
    if source.status is FetchStatus.OK:
        return f"{source.source}: {len(source.records)} record(s) returned"
    if source.status is FetchStatus.EMPTY:
        return f"{source.source}: no records returned"
    return f"{source.source}: unavailable"


def _case_context_proposal(draft: CaseContextDraft) -> dict[str, object]:
    proposal: dict[str, object] = {}
    if draft.body_site:
        proposal["case_body_site"] = draft.body_site
    if draft.region:
        proposal["case_region"] = draft.region
    if draft.location_role:
        proposal["case_location_role"] = draft.location_role
    if draft.symptoms:
        proposal["case_symptoms"] = list(draft.symptoms)
    if draft.other_symptoms:
        proposal["case_other_symptoms"] = "\n".join(draft.other_symptoms)
    if draft.onset_date:
        proposal["case_onset_date"] = date.fromisoformat(draft.onset_date)
    if draft.onset_duration:
        proposal["case_onset"] = draft.onset_duration
    if draft.exposure_history:
        proposal["case_exposure"] = "\n".join(draft.exposure_history)
    if draft.clinician_findings:
        proposal["case_clinician_findings"] = draft.clinician_findings
    return proposal


def _is_empty_case_value(value: object) -> bool:
    return value is None or value == "" or value == "Not specified" or value == []


def _fill_empty_case_fields() -> None:
    proposal = st.session_state.get("case_voice_proposal")
    if not isinstance(proposal, dict):
        return
    applied_fields = []
    skipped_fields = []
    for key, value in proposal.items():
        if _is_empty_case_value(st.session_state.get(key)):
            st.session_state[key] = value
            applied_fields.append(_VOICE_FIELD_LABELS[key])
        else:
            skipped_fields.append(_VOICE_FIELD_LABELS[key])
    st.session_state["case_voice_applied_fields"] = tuple(applied_fields)
    st.session_state["case_voice_skipped_fields"] = tuple(skipped_fields)
    st.session_state.pop("case_voice_proposal", None)
    st.session_state.pop("case_voice_proposal_transcript", None)


def _display_case_value(value: object) -> str:
    if _is_empty_case_value(value):
        return "empty"
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return str(value)


def _apply_case_voice_extraction(transcript: str, extraction: object) -> None:
    st.session_state.pop("case_voice_proposal", None)
    st.session_state.pop("case_voice_proposal_transcript", None)
    st.session_state.pop("case_voice_applied_fields", None)
    st.session_state.pop("case_voice_skipped_fields", None)
    st.session_state.pop("case_voice_error", None)
    try:
        draft = validate_case_context(extraction, transcript)
        proposal = _case_context_proposal(draft)
        if not proposal:
            raise ValueError(
                "No case details were found. Edit the transcript or try recording again."
            )
        st.session_state["case_voice_proposal"] = proposal
        st.session_state["case_voice_proposal_transcript"] = transcript
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        st.session_state["case_voice_error"] = str(error)


def _request_case_voice_extraction() -> None:
    st.session_state["case_voice_extract_request_id"] = uuid4().hex
    st.session_state.pop("case_voice_error", None)


def _enable_browser_speech_fallback() -> None:
    st.session_state["case_voice_transcription_mode"] = "browser"


def _render_case_voice_button() -> bool:
    if st.session_state.get("case_voice_transcription_mode") == "browser":
        status_message = (
            "Browser fallback selected. Tap the mic to start a new recording."
        )
    elif "case_voice_transcription_error" in st.session_state:
        status_message = "Whistle failed. Review the error and choose a fallback."
    elif st.session_state.get("case_voice_extract_request_id"):
        status_message = "Extracting case details locally with Needle…"
    elif "case_voice_proposal" in st.session_state:
        status_message = "Suggestions ready below. Review before applying."
    elif "case_voice_error" in st.session_state:
        status_message = "Extraction did not finish. Edit the transcript or try again."
    elif st.session_state.get("case_voice_transcript"):
        status_message = "Transcript ready. Review or edit it below."
    else:
        status_message = "Tap once to start; tap again when you are done speaking."

    current_transcript = st.session_state.get("case_voice_transcript", "")
    extraction_config = browser_extraction_config()
    voice_result = voice_capture(
        current_transcript if isinstance(current_transcript, str) else "",
        status_message,
        transcription_mode=st.session_state.get(
            "case_voice_transcription_mode", "whistle"
        ),
        transcription_result_event_id=st.session_state.get(
            "case_voice_transcription_result_event_id"
        ),
        extraction_request_id=st.session_state.get(
            "case_voice_extract_request_id"
        ),
        extraction_tool=extraction_config["tool"],
        extraction_system=extraction_config["system"],
        key="case_voice_capture",
    )
    new_transcript = bool(st.session_state.pop("case_voice_pending_extraction", False))
    if isinstance(voice_result, dict):
        event_id = voice_result.get("eventId")
        transcript = voice_result.get("transcript")
        kind = voice_result.get("kind")
        if isinstance(transcript, str) and kind == "draft":
            st.session_state["case_voice_transcript"] = transcript
            if st.session_state.get("case_voice_proposal_transcript") != transcript:
                st.session_state.pop("case_voice_proposal", None)
                st.session_state.pop("case_voice_proposal_transcript", None)
        if (
            kind in {"browser_error", "capture_error", "transcription_error"}
            and isinstance(event_id, str)
            and event_id != st.session_state.get("case_voice_last_event_id")
        ):
            st.session_state["case_voice_last_event_id"] = event_id
            message = voice_result.get("message")
            st.session_state["case_voice_transcription_error"] = (
                message if isinstance(message, str) else "Voice transcription failed."
            )
            st.session_state["case_voice_transcription_mode"] = "whistle"
        if (
            kind == "extraction_complete"
            and isinstance(event_id, str)
            and event_id == st.session_state.get("case_voice_extract_request_id")
            and event_id != st.session_state.get("case_voice_last_event_id")
        ):
            st.session_state["case_voice_last_event_id"] = event_id
            st.session_state.pop("case_voice_extract_request_id", None)
            extraction = voice_result.get("extraction")
            extraction_transcript = voice_result.get("transcript")
            if not isinstance(extraction_transcript, str):
                extraction_transcript = st.session_state.get(
                    "case_voice_transcript", ""
                )
            _apply_case_voice_extraction(extraction_transcript, extraction)
        if (
            kind == "extraction_error"
            and isinstance(event_id, str)
            and event_id == st.session_state.get("case_voice_extract_request_id")
            and event_id != st.session_state.get("case_voice_last_event_id")
        ):
            st.session_state["case_voice_last_event_id"] = event_id
            st.session_state.pop("case_voice_extract_request_id", None)
            message = voice_result.get("message")
            st.session_state["case_voice_error"] = (
                message if isinstance(message, str) else "Needle extraction failed."
            )
        if (
            kind == "complete"
            and isinstance(event_id, str)
            and isinstance(transcript, str)
            and event_id != st.session_state.get("case_voice_last_event_id")
        ):
            st.session_state["case_voice_last_event_id"] = event_id
            st.session_state["case_voice_transcript"] = transcript
            st.session_state["case_voice_transcription_result_event_id"] = event_id
            st.session_state["case_voice_transcription_mode"] = "whistle"
            st.session_state.pop("case_voice_transcription_error", None)
            new_transcript = True
    return new_transcript


def _render_case_voice_review(new_transcript: bool) -> None:
    transcript = st.session_state.get("case_voice_transcript", "")
    if not isinstance(transcript, str):
        transcript = ""
    proposal = st.session_state.get("case_voice_proposal")
    if (
        isinstance(proposal, dict)
        and st.session_state.get("case_voice_proposal_transcript") != transcript
    ):
        st.session_state.pop("case_voice_proposal", None)
        st.session_state.pop("case_voice_proposal_transcript", None)

    if st.button("Extract fields", key="extract_case_voice"):
        _request_case_voice_extraction()
        st.rerun()
    if new_transcript:
        _request_case_voice_extraction()
        st.rerun()

    error = st.session_state.get("case_voice_error")
    if isinstance(error, str):
        st.error(f"Could not extract case details: {error}")

    transcription_error = st.session_state.get("case_voice_transcription_error")
    if isinstance(transcription_error, str):
        st.error(f"Voice transcription failed: {transcription_error}")
    if st.session_state.get("case_voice_transcription_mode") == "browser":
        st.info(
            "Browser speech is selected. Tap the mic to start a new recording; "
            "audio may be processed by the browser provider."
        )
    elif isinstance(transcription_error, str):
        st.warning(
            "Browser speech recognition may send a new recording to the browser "
            "provider for processing."
        )
        st.button(
            "Use browser speech for next recording",
            key="case_voice_browser_fallback",
            on_click=_enable_browser_speech_fallback,
        )

    proposal = st.session_state.get("case_voice_proposal")
    if isinstance(proposal, dict) and proposal:
        st.markdown("**Review extracted fields**")
        st.caption(
            "Suggestions are shown for review. Filling applies them only to empty "
            "fields; anything already entered is left unchanged."
        )
        for key, value in proposal.items():
            icon = _VOICE_FIELD_ICONS[key]
            st.markdown(
                f":material/{icon}: **{_VOICE_FIELD_LABELS[key]}:** "
                f"{_display_case_value(value)}"
            )
            current_value = st.session_state.get(key)
            if not _is_empty_case_value(current_value):
                st.caption(
                    f"Already entered: {_display_case_value(current_value)} "
                    "(will be kept)."
                )
        has_empty_fields = any(
            _is_empty_case_value(st.session_state.get(key)) for key in proposal
        )
        st.button(
            "Fill empty fields",
            type="primary",
            disabled=not has_empty_fields,
            key="apply_case_voice",
            on_click=_fill_empty_case_fields,
        )
        if not has_empty_fields:
            st.info("All suggested fields already have values; nothing was changed.")

    applied_fields = st.session_state.get("case_voice_applied_fields")
    if applied_fields:
        message = f"Filled: {', '.join(applied_fields)}."
        skipped_fields = st.session_state.get("case_voice_skipped_fields", ())
        if skipped_fields:
            message += f" Kept existing values for: {', '.join(skipped_fields)}."
        st.success(message)
    elif applied_fields == ():
        st.info("No extracted fields were applied.")


_CONFIDENCE_BANDS = (
    (0.75, "green"),
    (0.50, "orange"),
    (0.00, "red"),
)


def _confidence_badge_color(confidence: float) -> str:
    """Map a model score to a traffic-light badge color."""
    for threshold, color in _CONFIDENCE_BANDS:
        if confidence >= threshold:
            return color
    return _CONFIDENCE_BANDS[-1][1]


def _render_confidence_bar(label: str, confidence: float | None) -> None:
    """Render one ranked condition with a native progress bar and score badge."""
    safe_label = plain_text(label)
    if confidence is None:
        st.markdown(f"**{safe_label}** — model score not available")
        return
    score = max(0.0, min(1.0, confidence))
    label_column, badge_column = st.columns([4, 1], vertical_alignment="center")
    label_column.markdown(f"**{safe_label}**")
    badge_column.badge(
        f"{score:.0%}",
        color=_confidence_badge_color(score),
        width="content",
    )
    st.progress(score)


def _render_photo_suggestions(photo: ClassificationResult) -> None:
    if photo.status is not FetchStatus.OK:
        st.info(photo.message or "Image suggestions are unavailable.")
        return
    if photo.low_confidence:
        st.warning(
            "The image model is uncertain. It may show an unsupported "
            "condition or an unclear photo."
        )
    for rank, suggestion in enumerate(photo.suggestions, start=1):
        if suggestion.is_uncertain:
            st.markdown(f"**{rank}. {UNCERTAIN_LABEL}**")
            st.caption("Not scored by the model.")
            continue
        _render_confidence_bar(
            f"{rank}. {suggestion.condition}",
            suggestion.confidence,
        )
    st.caption(
        f"Model: {photo.model_version or 'not recorded'}. Model scores are "
        "not probabilities that a condition is present. The model supports "
        "only a small set of skin-infection classes. Photo metadata is "
        "stripped before analysis; photo bytes are not included in graph "
        "evidence or exports."
    )


def _regional_context_items(
    sources: tuple[SourceResult, ...], region: str | None
) -> tuple[RegionalContextItem, ...]:
    if not region:
        return ()
    items = []
    for source_index, source in enumerate(sources):
        if source.status is not FetchStatus.OK:
            continue
        for record_index, record in enumerate(source.records[:2]):
            reporting_area = getattr(record, "reporting_area", None)
            record_name = (
                getattr(record, "pollutant_or_chemical", None)
                or getattr(record, "unit", None)
                or "regional record"
            )
            details = [
                f"Source: {plain_text(source.source)}",
                f"Region: {plain_text(reporting_area or region)}",
                f"Record: {plain_text(str(record_name))}",
            ]
            period = " – ".join(
                value
                for value in (
                    getattr(record, "period_start", None),
                    getattr(record, "period_end", None),
                )
                if value
            )
            value = getattr(record, "value", None)
            unit = getattr(record, "unit", None)
            if period:
                details.append(f"Period: {plain_text(period)}")
            if value is not None:
                details.append(f"Value: {value}")
            if unit:
                details.append(f"Unit: {plain_text(unit)}")
            quality_notes = getattr(record, "quality_notes", None)
            if quality_notes:
                details.append(f"Data note: {plain_text(quality_notes)}")
            environmental_factor_ids = _matched_environmental_factors(
                source.source, record
            )
            items.append(
                RegionalContextItem(
                    node_id=f"regional-context:{source_index}:{record_index}",
                    label=f"{plain_text(source.source)} · {plain_text(str(record_name))}",
                    details=" · ".join(details),
                    environmental_factor_ids=environmental_factor_ids,
                )
            )
    return tuple(items)


def _matched_environmental_factors(source: str, record: object) -> tuple[str, ...]:
    if source != "National Weather Service":
        return ()
    factor_ids = []
    value = getattr(record, "value", None)
    unit = str(getattr(record, "unit", "")).casefold()
    if isinstance(value, (int, float)):
        temperature_f = (
            float(value)
            if "f" in unit
            else float(value) * 9 / 5 + 32
            if "c" in unit
            else None
        )
        if temperature_f is not None and temperature_f >= 90:
            factor_ids.append("extreme_heat")
    quality_notes = str(getattr(record, "quality_notes", "") or "")
    humidity_match = re.search(r"\bRH:\s*(\d+(?:\.\d+)?)%", quality_notes)
    if humidity_match and float(humidity_match.group(1)) >= 80:
        factor_ids.append("high_humidity")
    return tuple(factor_ids)


def _climate_features(node_id: str, label: str) -> frozenset[str]:
    searchable = f"{node_id.replace('_', ' ')} {label}".casefold()
    return frozenset(
        feature for feature, pattern in _CLIMATE_FEATURES if pattern.search(searchable)
    )


def _infer_regional_climate_similarities(
    matches: tuple[CaseEvidenceMatch, ...],
    climate_matches: tuple[CaseEvidenceMatch, ...],
    regional_contexts: tuple[RegionalContextItem, ...],
    region: str | None,
) -> tuple[RegionalClimateSimilarity, ...]:
    if not region:
        return ()

    regional_features: set[str] = set()
    regional_factors: set[str] = set()
    directly_linked_nodes: set[str] = set()
    for match in climate_matches:
        if match.source_name.casefold() == region.casefold():
            factor_id, factor_name = str(match.edge.target_id), match.target_name
        elif match.target_name.casefold() == region.casefold():
            factor_id, factor_name = str(match.edge.source_id), match.source_name
        else:
            continue
        directly_linked_nodes.add(factor_id)
        regional_factors.add(factor_name)
        regional_features.update(_climate_features(factor_id, factor_name))
    for item in regional_contexts:
        for factor_id in item.environmental_factor_ids:
            factor_name = _ENVIRONMENTAL_FACTOR_LABELS.get(factor_id, factor_id)
            regional_factors.add(factor_name)
            regional_features.update(_climate_features(factor_id, factor_name))

    if len(regional_features) < 2:
        return ()

    similarities: dict[str, RegionalClimateSimilarity] = {}
    for match in matches:
        for node_id, label in (
            (str(match.edge.source_id), match.source_name),
            (str(match.edge.target_id), match.target_name),
        ):
            if (
                node_id in directly_linked_nodes
                or "climate" not in f"{node_id} {label}".casefold()
            ):
                continue
            climate_features = _climate_features(node_id, label)
            if len(climate_features) < 2 or not climate_features.issubset(
                regional_features
            ):
                continue
            similarities[node_id] = RegionalClimateSimilarity(
                edge_id=f"regional-climate-similarity:{node_id}",
                climate_node_id=node_id,
                climate_label=label,
                matched_features=tuple(sorted(climate_features)),
                regional_factors=tuple(sorted(regional_factors)),
            )
    return tuple(similarities.values())


def _browser_photo_classification(
    image_bytes: bytes,
) -> tuple[ClassificationResult | None, bool]:
    request_id = hashlib.sha256(image_bytes).hexdigest()
    if st.session_state.get("browser_photo_request_id") != request_id:
        st.session_state["browser_photo_request_id"] = request_id
        st.session_state.pop("browser_photo_result", None)
        st.session_state.pop("browser_photo_result_request_id", None)

    response = classify_image_in_browser(
        base64.b64encode(image_bytes).decode("ascii"),
        request_id,
        key="browser_photo_classifier",
    )
    if (
        isinstance(response, dict)
        and response.get("requestId") == request_id
        and response.get("kind") in {"classification", "error"}
        and st.session_state.get("browser_photo_result_request_id") != request_id
    ):
        if response["kind"] == "classification":
            scores = response.get("scores")
            try:
                if not isinstance(scores, list):
                    raise TypeError("The browser model returned invalid scores.")
                result = classification_from_probabilities(
                    scores,
                    version=model_version(),
                )
            except (TypeError, ValueError) as error:
                result = ClassificationResult(
                    status=FetchStatus.UNAVAILABLE,
                    message=f"Browser photo classification failed: {error}",
                    model_version=model_version(),
                )
        else:
            message = response.get("message")
            result = ClassificationResult(
                status=FetchStatus.UNAVAILABLE,
                message=(
                    f"Browser photo classification failed: {message}"
                    if isinstance(message, str)
                    else "Browser photo classification failed."
                ),
                model_version=model_version(),
            )
        st.session_state["browser_photo_result"] = result
        st.session_state["browser_photo_result_request_id"] = request_id

    result = st.session_state.get("browser_photo_result")
    ready = st.session_state.get("browser_photo_result_request_id") == request_id
    if isinstance(result, ClassificationResult) and ready:
        return result, False
    return None, True


def render_photo_panel(service: CaseAnalysisService) -> None:
    """Draw optional context/photo inputs and run the explicit case pipeline."""
    st.subheader("Case intake")
    st.caption(
        "Describe relevant case details or use the mic. Avoid names and addresses."
    )

    model_available, model_reason = model_status()
    new_transcript = _render_case_voice_button()

    with st.expander(
        "Case context (optional)",
        expanded=bool(
            st.session_state.get("case_voice_transcript")
            or st.session_state.get("case_voice_proposal")
            or st.session_state.get("case_voice_error")
            or st.session_state.get("case_voice_transcription_error")
        ),
    ):
        _render_case_voice_review(new_transcript)
        st.caption(
            "Whistle transcription and Needle extraction run locally in your "
            "browser. Model weights download from Cactus/Hugging Face on first "
            "use and are cached. If Whistle fails, browser speech is an optional "
            "user-selected fallback and may send audio to its provider. Type or "
            "paste a transcript if you prefer."
        )
        body_site = st.selectbox(
            "Body site / area of concern",
            ["Not specified", *BODY_SITE_OPTIONS],
            key="case_body_site",
        )
        case_region = st.selectbox(
            "Relevant state / region",
            ["Not specified", *REGION_OPTIONS],
            key="case_region",
            help="A state or broad region supports regional evidence; avoid a precise address.",
        )
        location_role = st.selectbox(
            "What does this location represent?",
            ["Not specified", *LOCATION_ROLE_OPTIONS],
            key="case_location_role",
        )
        onset_date = st.date_input(
            "Symptom onset date (optional)",
            value=None,
            key="case_onset_date",
        )
        selected_symptoms = st.multiselect(
            "Symptoms (optional)",
            SYMPTOM_OPTIONS,
            key="case_symptoms",
        )
        other_symptoms = st.text_area(
            "Other symptoms or health concern (optional)",
            key="case_other_symptoms",
            height=70,
        )
        onset_duration = st.text_input(
            "Onset / duration (optional)",
            placeholder="For example, began three days ago",
            key="case_onset",
        )
        exposure = st.text_area(
            "Relevant exposure history (optional)",
            placeholder="For example, soil, floodwater, travel, or workplace exposure",
            key="case_exposure",
            height=70,
        )
        clinician_findings = st.text_area(
            "Clinician-entered findings (optional)",
            key="case_clinician_findings",
            help="Not sent to external literature or regional APIs.",
        )
        st.caption(
            "When you analyze, broad region is sent to the selected public regional "
            "sources, symptom/exposure search terms go to Europe PMC, and the "
            "selected condition label goes to Wikimedia Commons for reference images. "
            "Photo bytes are processed by this app, not sent to those APIs; "
            "clinician-entered findings are not sent."
        )
        st.caption(
            "Onset date and location role are shown for clinician review but do not "
            "filter current source results."
        )

    manual_test_condition = None
    if model_available:
        close_up = st.file_uploader(
            "Skin photo (optional; close-up)",
            type=_IMAGE_TYPES,
            key="case_close_up_photo",
            help="The model analyzes this close-up and returns ranked suggestions.",
        )
    else:
        st.info(model_reason or "Image classification is unavailable.")
        manual_test_condition = st.selectbox(
            "Manual condition (test only)",
            options=tuple(CONDITION_NAMES.values()),
            index=None,
            placeholder="Select a supported condition",
            key="case_manual_test_condition",
            help=(
                "Simulates a classifier result to test related evidence and map "
                "updates. It does not run the image model."
            ),
        )
        close_up = None
    if manual_test_condition is not None:
        st.caption(
            "Manual test only: no photo is analyzed and no model prediction is made."
        )
    elif close_up is not None:
        try:
            st.image(load_image(close_up.getvalue()), width=180)
        except (OSError, ValueError) as error:
            st.warning(f"Could not preview the uploaded photo: {error}")

    symptoms = (
        *selected_symptoms,
        *(part.strip() for part in other_symptoms.splitlines() if part.strip()),
    )
    exposure_history = tuple(
        part.strip() for part in exposure.replace("\n", ";").split(";") if part.strip()
    )
    context = CaseContext(
        body_site=None if body_site == "Not specified" else body_site,
        region=None if case_region == "Not specified" else case_region,
        location_role=None if location_role == "Not specified" else location_role,
        symptoms=symptoms,
        onset_date=onset_date.isoformat() if onset_date else None,
        onset_duration=onset_duration.strip() or None,
        exposure_history=exposure_history,
        clinician_findings=clinician_findings.strip() or None,
    )
    image_bytes = (
        close_up.getvalue()
        if close_up is not None and manual_test_condition is None
        else None
    )
    browser_photo_result = None
    browser_inference_pending = False
    if is_browser_runtime():
        if image_bytes is not None:
            browser_photo_result, browser_inference_pending = (
                _browser_photo_classification(image_bytes)
            )
        else:
            for key in (
                "browser_photo_request_id",
                "browser_photo_result",
                "browser_photo_result_request_id",
            ):
                st.session_state.pop(key, None)

    signature = _case_signature(context, image_bytes, manual_test_condition)
    st.session_state["case_input_signature"] = signature
    stored = st.session_state.get(_RESULT_KEY)
    if isinstance(stored, dict) and stored.get("signature") != signature:
        st.session_state.pop("map_focus_condition", None)
        st.session_state.pop("graph_search_query", None)
        _clear_map_graph_focus()
        st.session_state["map_region_select_nationwide"] = (
            context.region or "All Mapped Regions"
        )

    if browser_inference_pending:
        st.info("Waiting for the in-browser photo model to finish.")
    elif browser_photo_result is not None:
        st.markdown("#### Skin-photo suggestions")
        _render_photo_suggestions(browser_photo_result)

    if st.button(
        "Analyze case",
        type="primary",
        key="analyze_case",
        disabled=browser_inference_pending,
    ):
        has_input = any(
            (
                context.body_site,
                context.region,
                context.location_role,
                context.symptoms,
                context.onset_date,
                context.onset_duration,
                context.exposure_history,
                context.clinician_findings,
                image_bytes,
                manual_test_condition,
            )
        )
        if not has_input:
            st.warning("Add at least one case detail, a broad region, or a skin photo.")
        else:
            with st.spinner("Gathering case-relevant evidence..."):
                result = service.analyze(
                    context,
                    image_bytes,
                    manual_test_condition=manual_test_condition,
                    precomputed_photo_result=browser_photo_result,
                    include_live_sources=not is_browser_runtime(),
                )
            st.session_state[_RESULT_KEY] = {
                "signature": signature,
                "result": result,
            }
            st.session_state["map_region_select_nationwide"] = (
                context.region or "All Mapped Regions"
            )
            st.session_state.pop("map_focus_condition", None)
            _clear_map_graph_focus()
            photo_result = result.photo_result
            if photo_result and not photo_result.low_confidence:
                condition = next(
                    (
                        suggestion.condition
                        for suggestion in photo_result.suggestions
                        if not suggestion.is_uncertain
                    ),
                    None,
                )
                if condition:
                    terms = condition_graph_terms(condition)
                    st.session_state["graph_search_query"] = terms[0]
                    st.session_state["map_focus_condition"] = terms
            else:
                focus_term = next(
                    iter((*context.symptoms, *context.exposure_history)), None
                )
                if focus_term:
                    st.session_state["graph_search_query"] = focus_term
            st.success("Case analysis complete. Review the results below.")


def render_case_review_status() -> None:
    """Show case-analysis state and provide a clear-case action."""
    stored = st.session_state.get(_RESULT_KEY)
    if not isinstance(stored, dict):
        st.caption("No case analysis has been run in this session.")
        return
    result = stored.get("result")
    if not isinstance(result, CaseAnalysisResult):
        st.warning("Stored case result is invalid; analyze the case again.")
        return
    if stored.get("signature") != st.session_state.get("case_input_signature"):
        st.warning(
            "Inputs changed since analysis. Run Analyze case to refresh the results."
        )
        return

    graph_count = len(result.graph_matches)
    paper_count = len(result.literature.records)
    st.caption(
        f"{graph_count} graph connection(s) · {paper_count} publication(s) · "
        f"{sum(len(source.records) for source in result.regional_sources)} regional record(s) · "
        f"{len(result.regional_surveillance)} disease-specific regional report(s)"
    )
    st.warning("Case-level decision support requires clinician review.")
    st.caption(
        "Clearing the result does not clear the entered intake fields or uploaded photo."
    )
    if st.button("Clear analysis result", key="clear_case_results"):
        st.session_state.pop(_RESULT_KEY, None)
        st.session_state.pop("map_focus_condition", None)
        st.session_state.pop("graph_search_query", None)
        _clear_map_graph_focus()
        st.rerun()


def _render_graph_matches(
    matches: tuple[CaseEvidenceMatch, ...],
    *,
    regional_matches: tuple[CaseEvidenceMatch, ...] = (),
    climate_matches: tuple[CaseEvidenceMatch, ...] = (),
    regional_contexts: tuple[RegionalContextItem, ...] = (),
    images: tuple[CommonsImage, ...] = (),
    selected_condition: str | None = None,
    selected_region: str | None = None,
) -> None:
    all_matches = (*matches, *regional_matches, *climate_matches)
    climate_similarities = _infer_regional_climate_similarities(
        all_matches,
        climate_matches,
        regional_contexts,
        selected_region,
    )
    st.markdown("#### Knowledge graph connections")
    if not all_matches and not regional_contexts and not images:
        st.caption("No matching graph connections were found for the entered terms.")
        return
    st.caption(
        f"{len(all_matches)} evidence connections · {len(images)} external image "
        f"references · {len(regional_contexts)} regional context records. Hover for "
        "details or select a connection to inspect its source. Regional records "
        "and image references are context, not evidence of personal exposure."
    )

    matches_by_edge = {str(match.edge.id): match for match in all_matches}
    context_edges: dict[str, tuple[RegionalContextItem, str | None]] = {}
    context_by_node = {item.node_id: item for item in regional_contexts}
    factor_contexts: dict[str, list[RegionalContextItem]] = {}
    for item in regional_contexts:
        context_edges[f"{item.node_id}:region"] = (item, None)
        for factor_id in item.environmental_factor_ids:
            context_edges[f"{item.node_id}:{factor_id}"] = (item, factor_id)
            factor_contexts.setdefault(factor_id, []).append(item)

    images_by_node = {f"commons-image:{image.page_id}": image for image in images}
    image_edges = {f"external-image:{image.page_id}": image for image in images}
    node_labels: dict[str, str] = {}
    node_matches: dict[str, list[CaseEvidenceMatch]] = {}
    environmental_node_ids = {
        factor_id
        for item in regional_contexts
        for factor_id in item.environmental_factor_ids
    }
    for match in climate_matches:
        if selected_region:
            if match.source_name.casefold() == selected_region.casefold():
                environmental_node_ids.add(str(match.edge.target_id))
            elif match.target_name.casefold() == selected_region.casefold():
                environmental_node_ids.add(str(match.edge.source_id))
    environmental_node_ids.update(
        similarity.climate_node_id for similarity in climate_similarities
    )
    for match in all_matches:
        for node_id, label in (
            (str(match.edge.source_id), match.source_name),
            (str(match.edge.target_id), match.target_name),
        ):
            node_labels[node_id] = label
            node_matches.setdefault(node_id, []).append(match)
    node_labels.update({item.node_id: item.label for item in regional_contexts})
    node_labels.update(
        {
            factor_id: _ENVIRONMENTAL_FACTOR_LABELS[factor_id]
            for factor_id in factor_contexts
            if factor_id in _ENVIRONMENTAL_FACTOR_LABELS
        }
    )
    node_labels.update(
        {
            node_id: f"Image {index}"
            for index, node_id in enumerate(images_by_node, start=1)
        }
    )
    if selected_condition:
        condition_terms = {
            term.casefold() for term in condition_graph_terms(selected_condition)
        }
        condition_node_id = next(
            (
                node_id
                for node_id, label in node_labels.items()
                if label.casefold() in condition_terms
            ),
            "case-selected-condition",
        )
        node_labels.setdefault(condition_node_id, selected_condition)
    else:
        condition_node_id = None
    region_node_id = next(
        (
            node_id
            for node_id, label in node_labels.items()
            if selected_region and label.casefold() == selected_region.casefold()
        ),
        f"case-region:{selected_region.casefold()}" if selected_region else None,
    )
    if selected_region and region_node_id:
        node_labels.setdefault(region_node_id, selected_region)

    edge_labels = {
        edge_id: _case_edge_label(match) for edge_id, match in matches_by_edge.items()
    }
    edge_labels.update(
        {
            edge_id: (
                f"{item.label} — "
                f"{'regional context' if factor_id is None else _ENVIRONMENTAL_FACTOR_LABELS.get(factor_id, factor_id)}"
            )
            for edge_id, (item, factor_id) in context_edges.items()
        }
    )
    edge_labels.update(
        {
            edge_id: f"External reference — {plain_text(image.title)}"
            for edge_id, image in image_edges.items()
        }
    )
    climate_similarity_edges = {
        similarity.edge_id: similarity for similarity in climate_similarities
    }
    edge_labels.update(
        {
            edge_id: (
                f"{plain_text(selected_region or 'Region')} — similar climate "
                f"→ {plain_text(similarity.climate_label)}"
            )
            for edge_id, similarity in climate_similarity_edges.items()
        }
    )
    for similarity in climate_similarities:
        node_labels.setdefault(similarity.climate_node_id, similarity.climate_label)
    valid_node_ids = set(node_labels)

    click = None
    graph_column, info_column = st.columns((1.45, 1))
    with graph_column:
        click = graph_component(
            _build_case_network(
                all_matches,
                regional_contexts=regional_contexts,
                related_images=images,
                selected_condition=selected_condition,
                selected_region=selected_region,
                environmental_node_ids=environmental_node_ids,
                climate_similarities=climate_similarities,
            ),
            height=390,
            key="case_evidence_network",
        )
    if click and click.get("clickedAt") != st.session_state.get(
        "case_evidence_last_click"
    ):
        st.session_state["case_evidence_last_click"] = click.get("clickedAt")
        clicked_edge = click.get("edgeId")
        clicked_node = click.get("nodeId")
        if isinstance(clicked_edge, str) and clicked_edge in edge_labels:
            st.session_state["case_graph_selection"] = {
                "kind": "edge",
                "id": clicked_edge,
            }
            st.session_state["case_graph_edge_select"] = clicked_edge
        elif isinstance(clicked_node, str) and clicked_node in valid_node_ids:
            st.session_state["case_graph_selection"] = {
                "kind": "node",
                "id": clicked_node,
            }
            st.session_state["case_graph_edge_select"] = None

    selection = st.session_state.get("case_graph_selection")
    if (
        not isinstance(selection, dict)
        or selection.get("kind")
        not in {
            "edge",
            "node",
        }
        or (selection.get("kind") == "edge" and selection.get("id") not in edge_labels)
        or (
            selection.get("kind") == "node"
            and selection.get("id") not in valid_node_ids
        )
    ):
        if matches_by_edge:
            selection = {"kind": "edge", "id": next(iter(matches_by_edge))}
        elif regional_contexts:
            selection = {"kind": "node", "id": regional_contexts[0].node_id}
        elif images_by_node:
            selection = {"kind": "node", "id": next(iter(images_by_node))}
        elif region_node_id:
            selection = {"kind": "node", "id": region_node_id}
        elif condition_node_id:
            selection = {"kind": "node", "id": condition_node_id}
        else:
            selection = None
        st.session_state["case_graph_selection"] = selection

    if st.session_state.get("case_graph_edge_select") not in edge_labels:
        selected_edge = (
            selection.get("id")
            if isinstance(selection, dict) and selection.get("kind") == "edge"
            else None
        )
        st.session_state["case_graph_edge_select"] = selected_edge
    with info_column:
        st.markdown("#### Connection details")
        if edge_labels:
            selected_edge = st.selectbox(
                "Inspect a connection",
                options=list(edge_labels),
                index=None,
                format_func=lambda edge_id: edge_labels[edge_id],
                key="case_graph_edge_select",
                placeholder="Select a connection",
            )
            if selected_edge:
                selection = {"kind": "edge", "id": selected_edge}
                st.session_state["case_graph_selection"] = selection

        if not isinstance(selection, dict):
            st.caption("Select a node or connection in the graph to inspect it.")
        else:
            with st.container(border=True):
                _render_case_graph_details(
                    selection,
                    matches_by_edge=matches_by_edge,
                    context_edges=context_edges,
                    context_by_node=context_by_node,
                    factor_contexts=factor_contexts,
                    images_by_node=images_by_node,
                    image_edges=image_edges,
                    climate_similarity_edges=climate_similarity_edges,
                    node_labels=node_labels,
                    node_matches=node_matches,
                    regional_contexts=regional_contexts,
                    region_node_id=region_node_id,
                    selected_region=selected_region,
                    environmental_node_ids=environmental_node_ids,
                )


def _render_case_graph_details(
    selection: dict[str, str],
    *,
    matches_by_edge: dict[str, CaseEvidenceMatch],
    context_edges: dict[str, tuple[RegionalContextItem, str | None]],
    context_by_node: dict[str, RegionalContextItem],
    factor_contexts: dict[str, list[RegionalContextItem]],
    images_by_node: dict[str, CommonsImage],
    image_edges: dict[str, CommonsImage],
    climate_similarity_edges: dict[str, RegionalClimateSimilarity],
    node_labels: dict[str, str],
    node_matches: dict[str, list[CaseEvidenceMatch]],
    regional_contexts: tuple[RegionalContextItem, ...],
    region_node_id: str | None,
    selected_region: str | None,
    environmental_node_ids: set[str],
) -> None:
    selected_id = selection["id"]
    if selection["kind"] == "edge":
        if selected_id in matches_by_edge:
            _render_evidence_detail(matches_by_edge[selected_id])
        elif selected_id in context_edges:
            item, factor_id = context_edges[selected_id]
            if factor_id:
                st.markdown(
                    f"**{plain_text(item.label)}** — forecast context for "
                    f"**{_ENVIRONMENTAL_FACTOR_LABELS.get(factor_id, factor_id)}**"
                )
                st.write(plain_text(item.details))
                st.caption(
                    "This broad forecast threshold is contextual only. It does not "
                    "establish personal exposure, health risk, or causation."
                )
            else:
                _render_regional_context_detail(item)
        elif selected_id in image_edges:
            _render_image_detail(image_edges[selected_id])
        elif selected_id in climate_similarity_edges:
            _render_climate_similarity_detail(
                climate_similarity_edges[selected_id],
                region=selected_region,
                related_matches=node_matches.get(
                    climate_similarity_edges[selected_id].climate_node_id, []
                ),
            )
        return

    if selected_id in images_by_node:
        _render_image_detail(images_by_node[selected_id])
        return
    if selected_id in context_by_node:
        _render_regional_context_detail(context_by_node[selected_id])
        return
    if selected_id == region_node_id:
        st.markdown(f"**{plain_text(selected_region or 'Selected region')}**")
        st.caption(
            "Regional records are linked to this place, not to an individual's "
            "exposure or diagnosis."
        )
        if regional_contexts:
            for item in regional_contexts:
                with st.expander(plain_text(item.label), expanded=False):
                    st.write(plain_text(item.details))
        related_matches = node_matches.get(selected_id, [])
        if related_matches:
            _render_related_graph_matches(related_matches)
        return

    label = node_labels.get(selected_id, selected_id)
    st.markdown(f"**{plain_text(label)}**")
    if selected_id in factor_contexts or selected_id in environmental_node_ids:
        st.caption(
            "Regional environmental-factor node. Its links to conditions are "
            "source-backed knowledge-graph claims; forecast context does not prove "
            "individual exposure."
        )
        for item in factor_contexts.get(selected_id, []):
            with st.expander(plain_text(item.label), expanded=False):
                st.write(plain_text(item.details))
    related_matches = node_matches.get(selected_id, [])
    if related_matches:
        _render_related_graph_matches(related_matches)
    elif selected_id not in factor_contexts:
        st.caption("No additional source details are recorded for this node.")


def _render_regional_context_detail(item: RegionalContextItem) -> None:
    st.markdown(f"**{plain_text(item.label)}**")
    st.write(plain_text(item.details))
    st.caption(
        "This public record is associated with the selected region. It does not "
        "establish personal exposure or a condition relationship."
    )


def _render_image_detail(image: CommonsImage) -> None:
    st.image(image.thumbnail_url, width=140)
    st.markdown(f"[{plain_text(image.title)}]({image.page_url})")
    st.caption(f"By {plain_text(image.creator or 'Creator not listed')}")
    if image.license_url:
        st.markdown(f"[{plain_text(image.license_name)}]({image.license_url})")
    else:
        st.caption(plain_text(image.license_name))
    st.caption("External reference only; not a classifier result or medical evidence.")


def _render_climate_similarity_detail(
    similarity: RegionalClimateSimilarity,
    *,
    region: str | None,
    related_matches: list[CaseEvidenceMatch],
) -> None:
    st.markdown(
        f"**{plain_text(region or 'Selected region')}** has climate features "
        f"similar to **{plain_text(similarity.climate_label)}**."
    )
    st.caption(
        "Heuristic match based on shared regional features: "
        f"{', '.join(similarity.matched_features)}."
    )
    st.write(
        "Regional factors: "
        + ", ".join(plain_text(item) for item in similarity.regional_factors)
    )
    st.caption(
        "This exploratory similarity is not a measured climate classification, "
        "disease-incidence estimate, or causal relationship."
    )
    if related_matches:
        _render_related_graph_matches(related_matches)


def _render_related_graph_matches(
    matches: list[CaseEvidenceMatch],
) -> None:
    st.caption("Connected knowledge-graph evidence")
    for match in matches[:4]:
        with st.expander(_case_edge_label(match), expanded=False):
            _render_evidence_detail(match)


def _render_evidence_detail(match: CaseEvidenceMatch) -> None:
    edge = match.edge
    st.markdown(
        f"**{plain_text(match.source_name)}** — "
        f"*{plain_text(match.relationship)}* → "
        f"**{plain_text(match.target_name)}**"
    )
    st.caption(
        f"{edge.evidence_state.label} · "
        f"{plain_text(edge.study_type or 'Source-backed evidence')}"
    )
    if edge.summary:
        st.write(plain_text(edge.summary))
    if edge.source_title and edge.source_url:
        st.markdown(f"[{plain_text(edge.source_title)}]({edge.source_url})")
    elif edge.source_title or edge.source_citation:
        st.caption(plain_text(edge.source_title or edge.source_citation or ""))
    else:
        st.caption("No source citation is recorded.")
    if edge.supporting_text or edge.limitations:
        st.markdown("**Supporting details**")
        if edge.supporting_text:
            st.markdown("**Supporting passage**")
            st.write(plain_text(edge.supporting_text))
        if edge.limitations:
            st.markdown("**Limitations**")
            st.write(plain_text(edge.limitations))


def _case_edge_label(match: CaseEvidenceMatch) -> str:
    return (
        f"{plain_text(match.source_name)} — "
        f"{plain_text(match.relationship)} → {plain_text(match.target_name)}"
    )


def _build_case_network(
    matches: tuple[CaseEvidenceMatch, ...],
    *,
    regional_contexts: tuple[RegionalContextItem, ...] = (),
    related_images: tuple[CommonsImage, ...] = (),
    selected_condition: str | None = None,
    selected_region: str | None = None,
    environmental_node_ids: set[str] | None = None,
    climate_similarities: tuple[RegionalClimateSimilarity, ...] = (),
) -> str:
    network = Network(
        height="390px",
        width="100%",
        directed=True,
        bgcolor="#2a2a2a",
        font_color="#ffffff",
        cdn_resources="in_line",
    )
    network.set_options(
        """
        {
          "physics": {
            "enabled": true,
            "barnesHut": {"gravitationalConstant": -4500, "springLength": 130},
            "stabilization": {"enabled": true, "iterations": 120}
          },
          "edges": {
            "smooth": {"enabled": true, "type": "continuous"},
            "font": {
              "size": 10,
              "align": "middle",
              "face": "Poppins, Segoe UI, sans-serif",
              "color": "#e5e7eb",
              "strokeWidth": 3,
              "strokeColor": "#2a2a2a"
            }
          },
          "interaction": {"hover": true, "tooltipDelay": 100},
          "nodes": {
            "font": {
              "size": 12,
              "face": "Poppins, Segoe UI, sans-serif",
              "color": "#ffffff",
              "strokeWidth": 0
            },
            "shape": "dot",
            "borderWidth": 2
          }
        }
        """
    )
    nodes: set[str] = set()
    node_labels: dict[str, str] = {}
    region_node_ids: set[str] = set()
    environmental_node_ids = set(environmental_node_ids or ())
    environmental_node_ids.update(
        similarity.climate_node_id for similarity in climate_similarities
    )
    for match in matches:
        edge = match.edge
        for node_id, label in (
            (str(edge.source_id), match.source_name),
            (str(edge.target_id), match.target_name),
        ):
            clean_label = plain_text(label)
            node_labels[node_id] = clean_label
            if selected_region and clean_label.casefold() == selected_region.casefold():
                region_node_ids.add(node_id)
            if node_id not in nodes:
                nodes.add(node_id)
                is_region = node_id in region_node_ids
                is_environmental_factor = (
                    node_id in environmental_node_ids
                    or node_id in _ENVIRONMENTAL_FACTOR_LABELS
                )
                network.add_node(
                    node_id,
                    label=clean_label,
                    title=clean_label,
                    color={
                        "background": (
                            "#0f766e"
                            if is_region
                            else "#4338a8"
                            if is_environmental_factor
                            else "#344054"
                        ),
                        "border": (
                            "#5eead4"
                            if is_region
                            else "#a5b4fc"
                            if is_environmental_factor
                            else "#98a2b3"
                        ),
                        "highlight": {
                            "background": (
                                "#115e59"
                                if is_region
                                else "#3730a3"
                                if is_environmental_factor
                                else "#475467"
                            ),
                            "border": (
                                "#99f6e4"
                                if is_region
                                else "#c7d2fe"
                                if is_environmental_factor
                                else "#d0d5dd"
                            ),
                        },
                    },
                    shape=(
                        "box"
                        if is_region
                        else "diamond"
                        if is_environmental_factor
                        else "dot"
                    ),
                    size=18,
                )
        tooltip = (
            f"{_case_edge_label(match)}\n"
            f"{plain_text(edge.summary or '')}\n"
            f"{plain_text(edge.source_title or edge.source_citation or 'No citation')}"
        )
        network.add_edge(
            str(edge.source_id),
            str(edge.target_id),
            id=str(edge.id),
            label=plain_text(match.relationship),
            title=tooltip,
            color=edge.evidence_state.color,
            dashes=edge.evidence_state.is_dashed,
            width=1.5,
            arrows="to",
        )
    condition_node_id = None
    if selected_condition:
        condition_terms = {
            term.casefold() for term in condition_graph_terms(selected_condition)
        }
        condition_node_id = next(
            (
                node_id
                for node_id, label in node_labels.items()
                if label.casefold() in condition_terms
            ),
            "case-selected-condition",
        )
        if condition_node_id not in nodes:
            nodes.add(condition_node_id)
            network.add_node(
                condition_node_id,
                label=plain_text(selected_condition),
                title=f"Selected condition: {plain_text(selected_condition)}",
                color={
                    "background": "#166534",
                    "border": "#4ade80",
                    "highlight": {"background": "#14532d", "border": "#86efac"},
                },
                shape="dot",
                size=20,
            )
        for index, image in enumerate(related_images, start=1):
            image_node_id = f"commons-image:{image.page_id}"
            network.add_node(
                image_node_id,
                label=f"Image {index}",
                title=(
                    f"{plain_text(image.title)}. "
                    f"By {plain_text(image.creator or 'creator not listed')}. "
                    f"License: {plain_text(image.license_name)}. "
                    f"License details: {plain_text(image.license_url or 'not supplied')}. "
                    f"Source: {plain_text(image.page_url)}. "
                    "External reference image, not diagnostic evidence."
                ),
                shape="image",
                image=image.thumbnail_url,
                size=32,
            )
            network.add_edge(
                condition_node_id,
                image_node_id,
                id=f"external-image:{image.page_id}",
                label="reference image",
                title=(
                    "External Wikimedia Commons image reference; not a classifier "
                    "output or scientific evidence."
                ),
                color="#64748b",
                dashes=True,
                arrows="to",
            )
    if selected_region and (regional_contexts or climate_similarities):
        region_node_id = next(
            (
                node_id
                for node_id, label in node_labels.items()
                if label.casefold() == selected_region.casefold()
            ),
            f"case-region:{selected_region.casefold()}",
        )
        if region_node_id not in nodes:
            nodes.add(region_node_id)
            network.add_node(
                region_node_id,
                label=plain_text(selected_region),
                title=f"Regional lookup target: {plain_text(selected_region)}",
                color={
                    "background": "#0f766e",
                    "border": "#5eead4",
                    "highlight": {"background": "#115e59", "border": "#99f6e4"},
                },
                shape="box",
                size=18,
            )
        for item in regional_contexts:
            network.add_node(
                item.node_id,
                label=plain_text(item.label[:36]),
                title=plain_text(item.details),
                color={
                    "background": "#854d0e",
                    "border": "#facc15",
                    "highlight": {"background": "#713f12", "border": "#fde047"},
                },
                shape="hexagon",
                size=16,
            )
            network.add_edge(
                region_node_id,
                item.node_id,
                id=f"{item.node_id}:region",
                label="regional context",
                title=(
                    "This public record is associated with the selected region; "
                    "it does not establish personal exposure or a condition link."
                ),
                color="#64748b",
                dashes=True,
                arrows="to",
            )
            for factor_id in item.environmental_factor_ids:
                factor_label = _ENVIRONMENTAL_FACTOR_LABELS.get(factor_id)
                if factor_label is None:
                    continue
                if factor_id not in nodes:
                    nodes.add(factor_id)
                    node_labels[factor_id] = factor_label
                    network.add_node(
                        factor_id,
                        label=factor_label,
                        title=(f"Knowledge-graph environmental factor: {factor_label}"),
                        color={
                            "background": "#4338a8",
                            "border": "#a5b4fc",
                            "highlight": {
                                "background": "#3730a3",
                                "border": "#c7d2fe",
                            },
                        },
                        shape="diamond",
                        size=19,
                    )
                network.add_edge(
                    item.node_id,
                    factor_id,
                    id=f"{item.node_id}:{factor_id}",
                    label="forecast context",
                    title=(
                        "NWS forecast context meets a broad environmental-factor "
                        "threshold. It does not establish personal exposure, risk, "
                        "or causation."
                    ),
                    color="#a5b4fc",
                    dashes=True,
                    arrows="to",
                )
        for similarity in climate_similarities:
            if similarity.climate_node_id not in nodes:
                nodes.add(similarity.climate_node_id)
                network.add_node(
                    similarity.climate_node_id,
                    label=plain_text(similarity.climate_label),
                    title="Heuristic climate similarity concept",
                    color={
                        "background": "#4338a8",
                        "border": "#a5b4fc",
                        "highlight": {
                            "background": "#3730a3",
                            "border": "#c7d2fe",
                        },
                    },
                    shape="diamond",
                    size=19,
                )
            network.add_edge(
                region_node_id,
                similarity.climate_node_id,
                id=similarity.edge_id,
                label="similar climate",
                title=(
                    "Heuristic similarity based on shared regional features: "
                    f"{', '.join(similarity.matched_features)}. This is not a "
                    "direct disease association or a causal claim."
                ),
                color="#facc15",
                dashes=True,
                arrows="to",
            )
    html = network.generate_html().replace(
        "border: 1px solid lightgray;", "border: 0;", 1
    )
    html = html.replace("</head>", f"<style>{_CASE_GRAPH_CSS}</style></head>", 1)
    return html.replace(
        "return network;",
        f"{_CASE_GRAPH_SCRIPT}\nreturn network;",
        1,
    )


def _render_regional_surveillance(
    matches: tuple[CaseEvidenceMatch, ...],
) -> None:
    if not matches:
        return
    regions = {match.target_name for match in matches}
    period = next(
        (match.edge.time_period for match in matches if match.edge.time_period),
        "the bundled reporting period",
    )
    with st.expander(
        f"CDC varicella surveillance · {len(regions)} jurisdictions",
        expanded=False,
    ):
        st.caption(
            f"Provisional cumulative year-to-date counts ({plain_text(period)}), "
            "not rates, diagnoses, or individual risk. Flagged or missing "
            "jurisdictions are omitted, not zero."
        )
        st.dataframe(
            [
                {
                    "Jurisdiction": plain_text(match.target_name),
                    "CDC report": plain_text(match.edge.summary or ""),
                }
                for match in matches
            ],
            hide_index=True,
            height=min(360, max(120, 38 + 35 * len(matches))),
            width="stretch",
        )
        source = matches[0].edge
        if source.source_title and source.source_url:
            st.markdown(f"[{plain_text(source.source_title)}]({source.source_url})")
        if source.limitations:
            st.caption(f"Limitations: {plain_text(source.limitations)}")


def _paper_claim_summaries(
    paper: dict[str, object], matches: tuple[CaseEvidenceMatch, ...]
) -> tuple[CaseEvidenceMatch, ...]:
    title = plain_text(str(paper.get("title") or "")).casefold()
    doi = plain_text(str(paper.get("doi") or "")).casefold()
    pmid = plain_text(str(paper.get("pmid") or "")).casefold()
    related = []
    for match in matches:
        edge = match.edge
        edge_title = plain_text(edge.source_title or "").casefold()
        edge_url = (edge.source_url or "").casefold()
        edge_citation = plain_text(edge.source_citation or "").casefold()
        title_match = bool(title and title == edge_title)
        doi_match = bool(doi and doi in edge_url)
        pmid_match = bool(pmid and pmid in edge_citation)
        if edge.summary and (title_match or doi_match or pmid_match):
            related.append(match)
    return tuple(related)


def _render_literature(
    source: SourceResult, graph_matches: tuple[CaseEvidenceMatch, ...]
) -> None:
    st.markdown(f"#### Related publications · {len(source.records)}")
    if source.status is not FetchStatus.OK:
        st.caption(source.message or _format_source_status(source))
        return
    for paper in source.records[:5]:
        title = plain_text(str(paper.get("title") or "Untitled publication"))
        with st.expander(title, expanded=False):
            details = " · ".join(
                plain_text(str(value))
                for value in (
                    paper.get("authorString"),
                    paper.get("journalTitle"),
                    paper.get("pubYear"),
                )
                if value
            )
            if details:
                st.caption(details)
            if paper.get("doi"):
                doi = plain_text(str(paper["doi"]))
                st.markdown(f"[doi:{doi}](https://doi.org/{doi})")
            elif paper.get("pmid"):
                st.markdown(
                    f"[PubMed PMID {paper['pmid']}]"
                    f"(https://pubmed.ncbi.nlm.nih.gov/{paper['pmid']}/)"
                )
            summaries = _paper_claim_summaries(paper, graph_matches)
            if summaries:
                st.caption("Related knowledge-graph evidence")
                for match in summaries[:3]:
                    st.caption(
                        f"{match.edge.evidence_state.label}: "
                        f"{plain_text(match.edge.summary or '')}"
                    )
            abstract = plain_text(str(paper.get("abstractText") or ""))
            if abstract:
                if not summaries:
                    preview = abstract[:420].rsplit(" ", 1)[0]
                    st.caption("No extracted graph summary; abstract preview:")
                    st.write(f"{preview}…" if len(abstract) > len(preview) else preview)
                st.markdown("**Full abstract (plain text)**")
                st.write(abstract)


def _render_regional_sources(sources: tuple[SourceResult, ...]) -> None:
    st.markdown("#### Regional observations")
    st.caption(
        "These records describe a broad region, not an individual's exposure. "
        "TRI is facility reporting, not ambient concentration; NWS values are "
        "forecast context and are not matched to symptom onset. The entered onset "
        "date does not filter these sources."
    )
    for source in sources:
        with st.expander(_format_source_status(source), expanded=False):
            if source.message:
                st.caption(source.message)
            for record in source.records[:5]:
                details = [
                    ("Area", getattr(record, "reporting_area", None)),
                    (
                        "Facility / station",
                        getattr(record, "station_or_facility_id", None),
                    ),
                    ("Record", getattr(record, "pollutant_or_chemical", None)),
                    (
                        "Period",
                        " – ".join(
                            value
                            for value in (
                                getattr(record, "period_start", None),
                                getattr(record, "period_end", None),
                            )
                            if value
                        )
                        or None,
                    ),
                    ("Value", getattr(record, "value", None)),
                    ("Unit", getattr(record, "unit", None)),
                ]
                st.markdown(
                    " · ".join(
                        f"**{label}:** {value}"
                        for label, value in details
                        if value is not None
                    )
                )
                quality_notes = getattr(record, "quality_notes", None)
                if quality_notes:
                    st.caption(quality_notes)


def _render_case_context_for_review() -> None:
    parts = []
    for label, key in (
        ("Area", "case_body_site"),
        ("Region", "case_region"),
        ("Location means", "case_location_role"),
        ("Onset date", "case_onset_date"),
        ("Onset / duration", "case_onset"),
    ):
        value = st.session_state.get(key)
        if value and value != "Not specified":
            parts.append(f"**{label}:** {value}")
    symptoms = st.session_state.get("case_symptoms", [])
    other_symptoms = st.session_state.get("case_other_symptoms", "").strip()
    if symptoms:
        parts.append(f"**Symptoms:** {', '.join(symptoms)}")
    if other_symptoms:
        parts.append(f"**Other concern:** {other_symptoms}")
    exposure = st.session_state.get("case_exposure", "").strip()
    if exposure:
        parts.append(f"**Exposure history:** {exposure}")

    with st.expander("Case context for clinician review", expanded=False):
        if parts:
            st.markdown(" · ".join(parts))
        else:
            st.caption("No additional case context was entered.")
        findings = st.session_state.get("case_clinician_findings", "").strip()
        if findings:
            st.markdown("**Clinician-entered findings**")
            st.write(findings)


def render_case_results() -> None:
    """Render the integrated, explicitly non-diagnostic case evidence view."""
    stored = st.session_state.get(_RESULT_KEY)
    if not isinstance(stored, dict):
        st.subheader("Case evidence review")
        st.caption(
            "Add any useful context, a broad region, or an optional skin photo, "
            "then choose Analyze case."
        )
        return
    if stored.get("signature") != st.session_state.get("case_input_signature"):
        st.subheader("Case evidence review")
        st.info("Case inputs have changed. Run Analyze case to refresh this evidence.")
        return
    result = stored.get("result")
    if not isinstance(result, CaseAnalysisResult):
        st.error("Case analysis result is invalid. Run Analyze case again.")
        return

    st.subheader("Case evidence review")
    st.warning(
        "This workflow does not diagnose. Results are evidence leads for education "
        "and clinician review; a clinician must review them before decision support."
    )
    _render_case_context_for_review()

    if result.photo_result is not None:
        photo = result.photo_result
        heading = (
            "Manual condition test"
            if photo.is_manual_test
            else "Skin-photo suggestions"
        )
        st.markdown(f"#### {heading}")
        if photo.is_manual_test:
            selected = next(
                (
                    suggestion
                    for suggestion in photo.suggestions
                    if not suggestion.is_uncertain
                ),
                None,
            )
            if selected:
                st.info(
                    f"Selected condition: {selected.condition}. No image model was run."
                )
            st.caption(
                "This tests condition-linked evidence and map updates only; it is "
                "not an image prediction or diagnosis."
            )
        elif photo.status is not FetchStatus.OK:
            st.info(photo.message or "Image suggestions are unavailable.")
        else:
            _render_photo_suggestions(photo)

    selected_condition = None
    photo = result.photo_result
    if photo and photo.status is FetchStatus.OK and not photo.low_confidence:
        suggestion = next(
            (item for item in photo.suggestions if not item.is_uncertain),
            None,
        )
        selected_condition = suggestion.condition if suggestion else None
    related_image_source = result.related_images
    related_images = (
        tuple(
            record
            for record in related_image_source.records
            if isinstance(record, CommonsImage)
        )
        if related_image_source and related_image_source.status is FetchStatus.OK
        else ()
    )
    if related_image_source and related_image_source.status is FetchStatus.UNAVAILABLE:
        st.caption(
            related_image_source.message
            or "External reference images are currently unavailable."
        )
    region_value = st.session_state.get("case_region")
    selected_region = (
        region_value
        if isinstance(region_value, str) and region_value != "Not specified"
        else None
    )
    regional_matches = tuple(
        match
        for match in result.regional_surveillance
        if selected_region
        and selected_region.casefold()
        in {match.source_name.casefold(), match.target_name.casefold()}
    )
    regional_contexts = _regional_context_items(
        result.regional_sources, selected_region
    )
    if result.graph_message:
        st.caption(result.graph_message)
    _render_graph_matches(
        result.graph_matches,
        regional_matches=regional_matches,
        climate_matches=tuple(
            match
            for match in result.regional_climate_matches
            if selected_region
            and selected_region.casefold()
            in {match.source_name.casefold(), match.target_name.casefold()}
        ),
        regional_contexts=regional_contexts,
        images=related_images,
        selected_condition=selected_condition,
        selected_region=selected_region,
    )
    _render_regional_surveillance(result.regional_surveillance)
    st.caption(
        "Publication search matches are not reviewed claims or proof of a "
        "relationship; inspect each source."
    )
    _render_literature(result.literature, result.graph_matches)
    _render_regional_sources(result.regional_sources)
