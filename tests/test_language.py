"""Tests for local plain-language rendering."""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from streamlit.testing.v1 import AppTest

from utils import language


def test_generate_rewrite_uses_selected_gemini_model(monkeypatch: Any) -> None:
    response = MagicMock()
    response.text = "Simple text"
    client = MagicMock()
    client.models.generate_content.return_value = response
    monkeypatch.setattr(language.genai, "Client", MagicMock(return_value=client))
    monkeypatch.setattr(language, "get_gemini_api_key", lambda: "test-key")

    result = language._generate_rewrite("Complex text", "gemini-3.1-flash-lite")

    assert result == "Simple text"
    client.models.generate_content.assert_called_once()
    call = client.models.generate_content.call_args.kwargs
    assert call["model"] == "gemini-3.1-flash-lite"
    assert "Complex text" in call["contents"]
    assert "medical claim" in call["config"].system_instruction


def test_gemini_error_explains_key_configuration(monkeypatch: Any) -> None:
    error_display = MagicMock()
    monkeypatch.setattr(language, "_liam_mode_selected", lambda: True)
    monkeypatch.setattr(
        language,
        "simplify_text",
        MagicMock(side_effect=RuntimeError("test request error")),
    )
    monkeypatch.setitem(language._ORIGINALS, "error", error_display)

    assert language._simplify_if_selected("Complex text") == "Complex text"

    message = error_display.call_args.args[0]
    assert "Gemini" in message
    assert "API key" in message


def test_text_with_user_entered_value_is_not_sent(monkeypatch: Any) -> None:
    simplify = MagicMock(return_value="Simplified")
    monkeypatch.setattr(language, "_liam_mode_selected", lambda: True)
    monkeypatch.setattr(language, "simplify_text", simplify)
    monkeypatch.setitem(
        language.st.session_state,
        language._PRIVATE_INPUTS_KEY,
        ["rash after gardening"],
    )

    text = "Symptoms: rash after gardening"
    assert language._simplify_if_selected(text) == text
    simplify.assert_not_called()


def test_short_user_selection_is_not_sent_as_part_of_public_text(
    monkeypatch: Any,
) -> None:
    simplify = MagicMock(return_value="Simplified")
    monkeypatch.setattr(language, "_liam_mode_selected", lambda: True)
    monkeypatch.setattr(language, "simplify_text", simplify)
    monkeypatch.setitem(language.st.session_state, language._PRIVATE_INPUTS_KEY, ["TN"])

    text = "Selected region: TN"
    assert language._simplify_if_selected(text) == text
    simplify.assert_not_called()


def test_user_text_widget_value_is_recorded_as_private(monkeypatch: Any) -> None:
    monkeypatch.setitem(language.st.session_state, language._PRIVATE_INPUTS_KEY, [])
    wrapped = language._wrap_streamlit_function(
        "text_input",
        lambda _label, **_kwargs: "private case note",
    )

    assert wrapped("Search", value="") == "private case note"
    assert "private case note" in language.st.session_state[
        language._PRIVATE_INPUTS_KEY
    ]


def test_text_renderer_changes_text_only_in_liam_mode(monkeypatch: Any) -> None:
    monkeypatch.setattr(language, "_liam_mode_selected", lambda: False)
    monkeypatch.setattr(language, "_simplify_if_selected", lambda text: f"Simple: {text}")
    wrapped = language._wrap_streamlit_function("caption", lambda text: text)

    assert wrapped("Complex text") == "Complex text"

    monkeypatch.setattr(language, "_liam_mode_selected", lambda: True)
    assert wrapped("Complex text") == "Simple: Complex text"


def test_option_labels_are_rewritten_without_changing_option_values(
    monkeypatch: Any,
) -> None:
    monkeypatch.setattr(language, "_liam_mode_selected", lambda: True)
    monkeypatch.setattr(language, "_simplify_if_selected", lambda text: f"Simple: {text}")

    def selectbox(label: str, options: list[str], **kwargs: Any) -> tuple[str, str, str]:
        return label, options[0], kwargs["format_func"](options[0])

    wrapped = language._wrap_streamlit_function("selectbox", selectbox)

    label, option_value, option_label = wrapped(
        "Condition",
        ["atopic dermatitis"],
        key="condition_select",
    )

    assert label == "Simple: Condition"
    assert option_value == "atopic dermatitis"
    assert option_label == "Simple: atopic dermatitis"


def test_trusted_title_and_styles_are_not_rewritten(monkeypatch: Any) -> None:
    monkeypatch.setattr(language, "_liam_mode_selected", lambda: True)
    simplify = MagicMock(side_effect=lambda text: f"Simple: {text}")
    monkeypatch.setattr(language, "_simplify_if_selected", simplify)
    wrapped = language._wrap_streamlit_function(
        "markdown",
        lambda body, **kwargs: (body, kwargs),
    )
    css = "<style>.brand-title { color: green; }</style>"

    body, options = wrapped(css, unsafe_allow_html=True)

    assert body == css
    assert options["unsafe_allow_html"] is True
    simplify.assert_not_called()


def test_app_simplifies_displayed_text_in_liam_mode(monkeypatch: Any) -> None:
    monkeypatch.setattr(
        language,
        "simplify_text",
        lambda text, _model: f"Simple: {text}",
    )
    app_path = Path(__file__).parents[1] / "streamlit_app.py"
    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    app.session_state["language_mode"] = "Liam"

    app.run()

    assert not app.exception
    assert app.caption[0].value.startswith("Simple:")
