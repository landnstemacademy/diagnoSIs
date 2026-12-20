"""AI configuration, credential resolution, and health validation."""

from __future__ import annotations

import logging
import os
import sys

logger = logging.getLogger(__name__)
if sys.platform != "emscripten":
    from dotenv import load_dotenv

    load_dotenv()

DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"
SUPPORTED_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
)


def get_gemini_api_key() -> str | None:
    try:
        import streamlit as st

        session_key = st.session_state.get("gemini_api_key")
        if isinstance(session_key, str) and session_key.strip():
            return session_key.strip()
    except (ImportError, AttributeError, KeyError) as exc:
        logger.debug("Streamlit session state unavailable: %s", exc)

    env_key = os.getenv("GEMINI_API_KEY")
    if env_key and env_key.strip():
        return env_key.strip()
    return None


def validate_gemini_key(api_key: str, model: str = DEFAULT_GEMINI_MODEL) -> tuple[bool, str]:
    clean_key = api_key.strip()
    if not clean_key:
        return False, "API key cannot be empty."

    try:
        from google import genai
        from google.genai import errors
    except ImportError as exc:
        return False, f"Gemini dependencies are unavailable: {exc}"

    try:
        # Metadata lookup validates the key and model without consuming generation quota.
        client = genai.Client(api_key=clean_key)
        client.models.get(model=model)
        return True, f"Verified connection with {model}."
    except (errors.APIError, RuntimeError, ValueError) as exc:
        return False, f"Validation failed: {exc}"
    except Exception as exc:  # noqa: BLE001
        return False, f"Validation failed: {exc}"
