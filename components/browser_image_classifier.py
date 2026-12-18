"""ONNX Runtime Web component for photo classification in the Pages demo."""

from collections.abc import Mapping
from pathlib import Path

import streamlit.components.v1 as components

_COMPONENT = components.declare_component(
    "browser_image_classifier",
    path=str(Path(__file__).parent / "image_classifier"),
)


def classify_image_in_browser(
    image_base64: str,
    request_id: str,
    key: str | None = None,
) -> Mapping[str, object] | None:
    value = _COMPONENT(
        image_base64=image_base64,
        request_id=request_id,
        default=None,
        height=42,
        key=key,
    )
    if isinstance(value, dict):
        return value
    return None
