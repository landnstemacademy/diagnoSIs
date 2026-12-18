from pathlib import Path

import pytest

from scripts import export_infection_model_onnx as exporter


def test_export_model_writes_configured_output_from_temporary_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "source.pt"
    checkpoint.write_bytes(b"checkpoint")
    output = tmp_path / "nested" / "converted.onnx"
    calls = {}
    sanitized = []

    class FakeYOLO:
        def __init__(self, path: str, *, task: str) -> None:
            calls["model_path"] = Path(path)
            calls["task"] = task

        def export(self, **kwargs: object) -> str:
            calls["export_args"] = kwargs
            exported = calls["model_path"].with_suffix(".onnx")
            exported.write_bytes(b"onnx model")
            return str(exported)

    monkeypatch.setattr(exporter, "YOLO", FakeYOLO)
    monkeypatch.setattr(exporter, "_sanitize_description", sanitized.append)

    result = exporter.export_model(
        checkpoint,
        output,
        image_size=320,
        opset=15,
    )

    assert result == output.resolve()
    assert output.read_bytes() == b"onnx model"
    assert checkpoint.read_bytes() == b"checkpoint"
    assert not checkpoint.with_suffix(".onnx").exists()
    assert calls["model_path"] != checkpoint.resolve()
    assert calls["task"] == "classify"
    assert len(sanitized) == 1
    assert sanitized[0] != output.resolve()
    assert calls["export_args"] == {
        "format": "onnx",
        "imgsz": 320,
        "dynamic": False,
        "simplify": False,
        "opset": 15,
        "device": "cpu",
    }


@pytest.mark.parametrize(
    ("output_name", "image_size", "opset", "error"),
    [
        ("model.pt", 224, 17, ValueError),
        ("model.onnx", 0, 17, ValueError),
        ("model.onnx", 224, 0, ValueError),
    ],
)
def test_export_model_rejects_invalid_export_options(
    tmp_path: Path,
    output_name: str,
    image_size: int,
    opset: int,
    error: type[Exception],
) -> None:
    checkpoint = tmp_path / "source.pt"
    checkpoint.write_bytes(b"checkpoint")

    with pytest.raises(error):
        exporter.export_model(
            checkpoint,
            tmp_path / output_name,
            image_size=image_size,
            opset=opset,
        )


def test_export_model_rejects_missing_checkpoint(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Model checkpoint not found"):
        exporter.export_model(
            tmp_path / "missing.pt",
            tmp_path / "model.onnx",
        )
