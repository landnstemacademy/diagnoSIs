"""Step 1: photo upload, clinical intake context, and ranked suggestions."""

import streamlit as st

from utils.image import (
    UNCERTAIN_LABEL,
    ClassificationResult,
    classify,
    load_image,
    model_status,
)
from utils.models import FetchStatus

_RESULT_KEY = "photo_classification"
_IMAGE_TYPES = ["jpg", "jpeg", "png", "webp"]


def _extract_search_term(condition_label: str) -> str:
    cleaned = condition_label.split("(")[0].strip()
    return cleaned.split("/")[0].strip()


def _show_result(result: ClassificationResult) -> None:
    if result.status is not FetchStatus.OK:
        st.warning(result.message or "Classification unavailable.")
        return

    if result.low_confidence:
        st.warning(
            "The model isn't confident about this photo. It may show a condition "
            "the model wasn't trained on, or the photo may be unclear."
        )

    for rank, suggestion in enumerate(result.suggestions, start=1):
        name_col, bar_col = st.columns([2, 3], vertical_alignment="center")
        name_col.markdown(f"**{rank}. {suggestion.condition}**")
        if suggestion.is_uncertain:
            bar_col.caption("Always an option: the model only knows 8 infection types.")
        else:
            bar_col.progress(
                suggestion.confidence or 0.0,
                text=f"{suggestion.confidence:.0%} model confidence",
            )
            term = _extract_search_term(suggestion.condition)
            if bar_col.button(f"Explore '{term}' in graph", key=f"pivot_{rank}"):
                st.session_state["graph_search_query"] = term
                st.toast(
                    f"Graph search set to '{term}'. Switch to the Network Graph tab to inspect.",
                    icon=":material/hub:",
                )

    st.caption(
        f"Model: {result.model_version}. Suggestions are unreviewed hypotheses "
        "from an image model, not a diagnosis. Photo metadata (EXIF) was removed "
        "before analysis and the photo was not stored."
    )


def render_photo_panel() -> None:
    """Draws clinical intake inputs, photo uploader, and suggestions."""
    st.subheader("Step 1 · Clinical Case Intake & Photo Analysis")
    st.caption(
        "Upload an affected area photo to generate candidate condition hypotheses, "
        "document observational history, and cross-reference regional evidence."
    )

    available, reason = model_status()
    if not available:
        st.info(reason)

    upload_col, result_col = st.columns([1.1, 1.3], gap="large")
    with upload_col:
        with st.expander("Clinical Case Context (Optional)", expanded=True):
            body_site = st.selectbox(
                "Anatomical Body Site",
                ["Unspecified", "Face / Head", "Neck / Torso", "Upper Extremity / Hand", "Lower Extremity / Foot", "Generalized"],
                key="case_body_site",
            )
            symptoms = st.multiselect(
                "Observed Symptoms",
                ["Erythema (redness)", "Pruritus (itching)", "Pain / tenderness", "Edema (swelling)", "Purulent drainage", "Vesicles / blisters", "Desquamation (scaling)"],
                key="case_symptoms",
            )
            onset = st.text_input("Onset / Duration (e.g. 3 days ago)", key="case_onset")
            exposure = st.text_input("Environmental / Exposure History (e.g. soil, floodwater, outdoor travel)", key="case_exposure")

        st.markdown("##### Photo Upload")
        close_up = st.file_uploader("Close-up photo of lesion / rash", type=_IMAGE_TYPES)
        wide = st.file_uploader("Wider orientation photo (optional)", type=_IMAGE_TYPES)
        if close_up is not None:
            preview = [load_image(close_up.getvalue())]
            if wide is not None:
                preview.append(load_image(wide.getvalue()))
            st.image(preview, width=180)
        analyze = st.button(
            "Analyze Photo", type="primary", disabled=close_up is None or not available
        )

    if analyze and close_up is not None:
        with st.spinner("Analyzing photo…"):
            st.session_state[_RESULT_KEY] = classify(load_image(close_up.getvalue()))
    if close_up is None:
        st.session_state.pop(_RESULT_KEY, None)

    with result_col:
        st.markdown("##### Model Suggestions & Evidence Pivots")
        result = st.session_state.get(_RESULT_KEY)
        if result is None:
            st.caption(
                "Upload a close-up and press Analyze to see ranked suggestions. "
                f"'{UNCERTAIN_LABEL}' is always included."
            )
        else:
            _show_result(result)
            if body_site != "Unspecified" or symptoms:
                st.markdown("---")
                st.markdown("###### Documented Clinician Intake Context")
                summary_parts = []
                if body_site != "Unspecified":
                    summary_parts.append(f"**Site:** {body_site}")
                if symptoms:
                    summary_parts.append(f"**Symptoms:** {', '.join(symptoms)}")
                if onset:
                    summary_parts.append(f"**Onset:** {onset}")
                if exposure:
                    summary_parts.append(f"**Exposures:** {exposure}")
                st.markdown(" · ".join(summary_parts))
