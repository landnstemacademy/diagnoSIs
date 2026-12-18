"""Validated, temporary-file-backed audio transcription with Cactus Whistle."""

from __future__ import annotations

import base64
import binascii
import io
import os
import tempfile
import wave
from pathlib import Path

SAMPLE_RATE = 16_000
MAX_RECORDING_SECONDS = 60
MAX_AUDIO_BYTES = 44 + SAMPLE_RATE * MAX_RECORDING_SECONDS * 2
MAX_ENCODED_AUDIO_CHARS = 4 * ((MAX_AUDIO_BYTES + 2) // 3)


def _decode_audio(audio_base64: str) -> bytes:
    if not isinstance(audio_base64, str) or not audio_base64:
        raise ValueError("No audio recording was received.")
    if len(audio_base64) > MAX_ENCODED_AUDIO_CHARS:
        raise ValueError("Recording exceeds the 60-second limit.")
    try:
        audio = base64.b64decode(audio_base64, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError("The audio recording could not be decoded.") from error
    if len(audio) > MAX_AUDIO_BYTES:
        raise ValueError("Recording exceeds the 60-second limit.")

    try:
        with wave.open(io.BytesIO(audio), "rb") as wav:
            if (
                wav.getnchannels() != 1
                or wav.getsampwidth() != 2
                or wav.getframerate() != SAMPLE_RATE
                or wav.getcomptype() != "NONE"
                or wav.getnframes() == 0
                or wav.getnframes() > SAMPLE_RATE * MAX_RECORDING_SECONDS
            ):
                raise ValueError(
                    "Audio must be uncompressed, 16 kHz, mono, and no longer than 60 seconds."
                )
            expected_size = wav.getnframes() * 2
            if len(wav.readframes(wav.getnframes())) != expected_size:
                raise ValueError("The WAV recording is truncated.")
    except (wave.Error, EOFError) as error:
        raise ValueError("The audio recording is not a valid WAV file.") from error
    return audio


def transcribe_case_audio(audio_base64: str) -> str:
    """Run Whistle on a validated WAV recording and always delete the temporary file."""
    audio = _decode_audio(audio_base64)
    os.environ.setdefault("CACTUS_TELEMETRY", "0")

    import cactus

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temporary:
            temporary.write(audio)
            temporary_path = Path(temporary.name)
        result = cactus.transcribe(str(temporary_path))
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    if not isinstance(result, dict):
        raise TypeError("Whistle returned an invalid transcription result.")
    transcript = result.get("text")
    if not isinstance(transcript, str) or not transcript.strip():
        raise ValueError("Whistle could not detect speech. Try recording again.")
    return transcript.strip()
