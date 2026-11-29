"""Tests for the AI discovery dashboard integration."""

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_ai_discovery_is_rendered_in_dashboard() -> None:
    app = AppTest.from_file(
        str(Path(__file__).parents[1] / "streamlit_app.py"), default_timeout=30
    ).run()

    assert not app.exception
    assert any(
        "AI Pattern & Discovery Hub" in subheader.value
        for subheader in app.subheader
    )
    assert any(
        selectbox.label == "Gemini Model" for selectbox in app.selectbox
    )
