"""Case intake, optional skin-photo suggestions, and sourced evidence review."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict

import streamlit as st

from utils.case_pipeline import (
    CaseAnalysisResult,
    CaseAnalysisService,
    CaseContext,
    CaseEvidenceMatch,
    SourceResult,
)
from utils.image import UNCERTAIN_LABEL, load_image, model_status
from utils.models import FetchStatus
from utils.providers import STATE_ABBRS
from utils.text import plain_text

_RESULT_KEY = "case_analysis_result"
_IMAGE_TYPES = ["jpg", "jpeg", "png", "webp"]
_SYMPTOMS = [
    "Erythema (redness)",
    "Pruritus (itching)",
    "Pain / tenderness",
    "Edema (swelling)",
    "Purulent drainage",
    "Vesicles / blisters",
    "Desquamation (scaling)",
]


def _case_signature(context: CaseContext, image_bytes: bytes | None) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps(asdict(context), sort_keys=True).encode())
    if image_bytes:
        digest.update(hashlib.sha256(image_bytes).digest())
    return digest.hexdigest()


def _extract_search_term(condition_label: str) -> str:
    cleaned = condition_label.split("(")[0].strip()
    return cleaned.split("/")[0].strip()


def _format_source_status(source: SourceResult) -> str:
    if source.status is FetchStatus.OK:
        return f"{source.source}: {len(source.records)} record(s) returned"
    if source.status is FetchStatus.EMPTY:
        return f"{source.source}: no records returned"
    return f"{source.source}: unavailable"


def render_photo_panel(service: CaseAnalysisService) -> None:
    """Draw optional context/photo inputs and run the explicit case pipeline."""
    st.subheader("Case intake")
    st.caption(
        "Enter only what is useful. A broad region is enough; do not enter a name, "
        "address, or other identifying details."
    )

    model_available, model_reason = model_status()
    with st.expander("Case context (optional)", expanded=False):
        body_site = st.selectbox(
            "Body site / area of concern",
            [
                "Not specified",
                "Skin / visible lesion",
                "Face / head",
                "Neck / torso",
                "Upper extremity / hand",
                "Lower extremity / foot",
                "Generalized",
                "Other / not listed",
            ],
            key="case_body_site",
        )
        region_options = [
            "Not specified",
            *sorted(
                {name.title() for name in (*STATE_ABBRS, "district of columbia")},
                key=str.casefold,
            ),
        ]
        case_region = st.selectbox(
            "Relevant state / region",
            region_options,
            key="case_region",
            help="A state or broad region supports regional evidence; avoid a precise address.",
        )
        location_role = st.selectbox(
            "What does this location represent?",
            ["Not specified", "Home", "Work", "Possible exposure site"],
            key="case_location_role",
        )
        onset_date = st.date_input(
            "Symptom onset date (optional)",
            value=None,
            key="case_onset_date",
        )
        selected_symptoms = st.multiselect(
            "Symptoms (optional)",
            _SYMPTOMS,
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
            "sources and symptom/exposure search terms to Europe PMC. Photo bytes "
            "are processed by this app, not sent to those data APIs; clinician-entered "
            "findings are not sent."
        )
        st.caption(
            "Onset date and location role are shown for clinician review but do not "
            "filter current source results."
        )

    if not model_available:
        st.info(model_reason)
    close_up = st.file_uploader(
        "Skin photo (optional; close-up)",
        type=_IMAGE_TYPES,
        key="case_close_up_photo",
        help="Automated suggestions are limited to the supported skin-photo classes.",
    )
    wide = st.file_uploader(
        "Wider orientation photo (optional)",
        type=_IMAGE_TYPES,
        key="case_wide_photo",
    )
    if close_up is not None:
        try:
            preview = [load_image(close_up.getvalue())]
            if wide is not None:
                preview.append(load_image(wide.getvalue()))
            st.image(preview, width=180)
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
    image_bytes = close_up.getvalue() if close_up is not None else None
    signature = _case_signature(context, image_bytes)
    st.session_state["case_input_signature"] = signature
    stored = st.session_state.get(_RESULT_KEY)
    if isinstance(stored, dict) and stored.get("signature") != signature:
        st.session_state.pop("map_focus_condition", None)
        st.session_state.pop("graph_search_query", None)
        st.session_state["map_region_select_nationwide"] = (
            context.region or "All Mapped Regions"
        )

    if st.button("Analyze case", type="primary", key="analyze_case"):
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
            )
        )
        if not has_input:
            st.warning("Add at least one case detail, a broad region, or a skin photo.")
        else:
            with st.spinner("Gathering case-relevant evidence..."):
                result = service.analyze(context, image_bytes)
            st.session_state[_RESULT_KEY] = {
                "signature": signature,
                "result": result,
            }
            st.session_state["map_region_select_nationwide"] = (
                context.region or "All Mapped Regions"
            )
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
                    term = _extract_search_term(condition)
                    st.session_state["graph_search_query"] = term
                    st.session_state["map_focus_condition"] = term
            else:
                focus_term = next((*context.symptoms, *context.exposure_history), None)
                if focus_term:
                    st.session_state["graph_search_query"] = focus_term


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
        f"{sum(len(source.records) for source in result.regional_sources)} regional record(s)"
    )
    st.warning("Case-level decision support requires clinician review.")
    st.caption(
        "Clearing the result does not clear the entered intake fields or uploaded photo."
    )
    if st.button("Clear analysis result", key="clear_case_results"):
        st.session_state.pop(_RESULT_KEY, None)
        st.session_state.pop("map_focus_condition", None)
        st.session_state.pop("graph_search_query", None)
        st.rerun()


def _render_graph_matches(matches: tuple[CaseEvidenceMatch, ...]) -> None:
    st.markdown("#### Knowledge graph connections")
    if not matches:
        st.caption("No matching graph connections were found for the entered terms.")
        return
    for match in matches[:8]:
        edge = match.edge
        with st.container(border=True):
            st.markdown(
                f"**{plain_text(match.source_name)}** — "
                f"*{plain_text(match.relationship)}* → "
                f"**{plain_text(match.target_name)}**"
            )
            st.caption(edge.evidence_state.label)
            if edge.summary:
                st.write(plain_text(edge.summary))
            if edge.source_title and edge.source_url:
                st.markdown(f"[{plain_text(edge.source_title)}]({edge.source_url})")
            elif edge.source_title:
                st.caption(plain_text(edge.source_title))
            elif edge.source_citation:
                st.caption(plain_text(edge.source_citation))
            else:
                st.caption("No source citation is recorded.")
            if edge.supporting_text:
                with st.expander("Supporting passage", expanded=False):
                    st.write(plain_text(edge.supporting_text))
            if edge.limitations:
                st.caption(f"Limitations: {plain_text(edge.limitations)}")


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
    st.markdown("#### Related publications")
    if source.status is not FetchStatus.OK:
        st.caption(source.message or _format_source_status(source))
        return
    for paper in source.records[:5]:
        title = plain_text(str(paper.get("title") or "Untitled publication"))
        st.markdown(f"**{title}**")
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
            st.caption("Related knowledge-graph summaries")
            for match in summaries[:3]:
                st.write(
                    f"**{match.edge.evidence_state.label}:** "
                    f"{plain_text(match.edge.summary or '')}"
                )
        abstract = plain_text(str(paper.get("abstractText") or ""))
        if abstract:
            if not summaries:
                preview = abstract[:420].rsplit(" ", 1)[0]
                st.caption(
                    "No extracted graph summary is available; plain-text abstract preview:"
                )
                st.write(f"{preview}…" if len(abstract) > len(preview) else preview)
            with st.expander("Full abstract (plain text)", expanded=False):
                st.write(abstract)
        st.divider()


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
        st.markdown("#### Skin-photo suggestions")
        photo = result.photo_result
        if photo.status is not FetchStatus.OK:
            st.info(photo.message or "Image suggestions are unavailable.")
        else:
            if photo.low_confidence:
                st.warning(
                    "The image model is uncertain. It may show an unsupported "
                    "condition or an unclear photo."
                )
            for rank, suggestion in enumerate(photo.suggestions, start=1):
                if suggestion.is_uncertain:
                    st.markdown(f"**{rank}. {UNCERTAIN_LABEL}**")
                    continue
                score = (
                    f"{suggestion.confidence:.0%}"
                    if suggestion.confidence is not None
                    else "not available"
                )
                st.markdown(f"**{rank}. {suggestion.condition}** — model score {score}")
            st.caption(
                f"Model: {photo.model_version or 'not recorded'}. Model scores are "
                "not probabilities that a condition is present. The model supports "
                "only a small set of skin-infection classes. Photo metadata is "
                "stripped before analysis; photo bytes are not included in graph "
                "evidence or exports."
            )

    if result.graph_message:
        st.caption(result.graph_message)
    _render_graph_matches(result.graph_matches)
    st.caption(
        "Publication search matches are not reviewed claims or proof of a "
        "relationship; inspect each source."
    )
    _render_literature(result.literature, result.graph_matches)
    _render_regional_sources(result.regional_sources)
