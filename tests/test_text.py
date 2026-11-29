"""Tests for sanitizing external HTML-formatted text."""

from utils.text import plain_text


def test_plain_text_removes_html_tags_and_decodes_entities() -> None:
    assert (
        plain_text("<p>Air pollution &amp; <i>eczema</i>.</p><p>Second paragraph.</p>")
        == "Air pollution & eczema. Second paragraph."
    )


def test_plain_text_removes_escaped_html_and_script_content() -> None:
    assert (
        plain_text("&lt;b&gt;Finding&lt;/b&gt;<script>alert(1)</script>") == "Finding"
    )
