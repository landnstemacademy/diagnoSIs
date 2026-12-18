import base64
import io
import wave

import cactus
import pytest

from utils.ai.whistle import (
    MAX_RECORDING_SECONDS,
    SAMPLE_RATE,
    _decode_audio,
    transcribe_case_audio,
)


def _wav_base64(
    *,
    sample_rate: int = SAMPLE_RATE,
    channels: int = 1,
    sample_width: int = 2,
    frames: int = SAMPLE_RATE,
) -> str:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(sample_width)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\0" * frames * channels * sample_width)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def test_decode_audio_accepts_supported_wav() -> None:
    audio = _decode_audio(_wav_base64())

    assert audio.startswith(b"RIFF")
    assert audio[24:28] == SAMPLE_RATE.to_bytes(4, "little")


@pytest.mark.parametrize(
    "audio",
    [
        "",
        "not base64",
        _wav_base64(sample_rate=44_100),
        _wav_base64(channels=2),
        _wav_base64(sample_width=1),
        _wav_base64(frames=SAMPLE_RATE * (MAX_RECORDING_SECONDS + 1)),
    ],
)
def test_decode_audio_rejects_invalid_or_overlong_wav(audio: str) -> None:
    with pytest.raises(ValueError):
        _decode_audio(audio)


def test_transcribe_case_audio_deletes_temporary_wav_after_success(
    monkeypatch,
) -> None:
    paths = []

    def transcribe(path):
        from pathlib import Path

        temporary_path = Path(path)
        paths.append(temporary_path)
        assert temporary_path.exists()
        return {"text": " Tennessee "}

    monkeypatch.setattr(cactus, "transcribe", transcribe)

    assert transcribe_case_audio(_wav_base64()) == "Tennessee"
    assert len(paths) == 1
    assert not paths[0].exists()


def test_transcribe_case_audio_deletes_temporary_wav_after_model_error(
    monkeypatch,
) -> None:
    paths = []

    def transcribe(path):
        from pathlib import Path

        temporary_path = Path(path)
        paths.append(temporary_path)
        assert temporary_path.exists()
        raise RuntimeError("Whistle unavailable")

    monkeypatch.setattr(cactus, "transcribe", transcribe)

    with pytest.raises(RuntimeError, match="Whistle unavailable"):
        transcribe_case_audio(_wav_base64())

    assert len(paths) == 1
    assert not paths[0].exists()


def test_transcribe_case_audio_reports_silence(monkeypatch) -> None:
    monkeypatch.setattr(cactus, "transcribe", lambda _path: {"text": " "})

    with pytest.raises(ValueError, match="could not detect speech"):
        transcribe_case_audio(_wav_base64())
