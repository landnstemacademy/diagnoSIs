"""Audio capture and editable transcript component for optional case context."""

from collections.abc import Mapping
from pathlib import Path

import streamlit.components.v1 as components

_COMPONENT = components.declare_component(
    "case_voice_capture",
    path=str(Path(__file__).with_name("voice_capture")),
)


def voice_capture(
    transcript: str,
    status_message: str,
    transcription_mode: str = "whistle",
    transcription_result_event_id: str | None = None,
    extraction_request_id: str | None = None,
    extraction_tool: Mapping[str, object] | None = None,
    extraction_system: str | None = None,
    key: str | None = None,
) -> Mapping[str, object] | None:
    value = _COMPONENT(
        transcript=transcript,
        status_message=status_message,
        transcription_mode=transcription_mode,
        transcription_result_event_id=transcription_result_event_id,
        extraction_request_id=extraction_request_id,
        extraction_tool=extraction_tool,
        extraction_system=extraction_system,
        default=None,
        height=132,
        key=key,
    )
    if isinstance(value, dict):
        return value
    return None
