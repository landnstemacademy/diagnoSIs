"""AI configuration, credential resolution, and health validation."""

from __future__ import annotations

import logging
import os

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

logger = logging.getLogger(__name__)
load_dotenv()

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
SUPPORTED_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-2.5-flash",
    "gemini-1.5-flash",
    "gemini-2.5-pro",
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
        # Minimal probe token budget prevents consuming free quota during health checks.
        client = genai.Client(api_key=clean_key)
        response = client.models.generate_content(
            model=model,
            contents="Respond with 'OK'.",
            config=types.GenerateContentConfig(
                max_output_tokens=5,
                temperature=0.0,
            ),
        )
        if response.text:
            return True, f"Verified connection with {model}."
        return False, "Model returned an empty verification response."
    except (errors.APIError, RuntimeError, ValueError) as exc:
        return False, f"Validation failed: {exc}"
    except Exception as exc:  # noqa: BLE001
        return False, f"Validation failed: {exc}"
