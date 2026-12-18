"""Export the trained skin-infection classifier to ONNX.

Usage:
    uv run --with onnx python scripts/export_infection_model_onnx.py
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "yolo11s_infection_cls.pt"
DEFAULT_OUTPUT = ROOT / "models" / "yolo11s_infection_cls.onnx"
DEFAULT_IMAGE_SIZE = 224
DEFAULT_OPSET = 17


def _sanitize_description(model_path: Path) -> None:
    try:
        import onnx
    except ImportError as error:
        raise RuntimeError(
            "The ONNX Python package is required. Run the exporter with "
            "`uv run --with onnx python scripts/export_infection_model_onnx.py`."
        ) from error

    model = onnx.load(str(model_path))
    for metadata in model.metadata_props:
        if metadata.key == "description":
            metadata.value = "YOLO11s skin-infection classification model."
    onnx.save(model, str(model_path))


def export_model(
    model_path: Path,
    output_path: Path,
    *,
    image_size: int = DEFAULT_IMAGE_SIZE,
    opset: int = DEFAULT_OPSET,
) -> Path:
    """Export a YOLO classification checkpoint to a single ONNX file."""
    model_path = model_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    if model_path == output_path:
        raise ValueError("The ONNX output path must differ from the checkpoint path.")
    if output_path.suffix.lower() != ".onnx":
        raise ValueError("The output path must use the .onnx extension.")
    if image_size < 1:
        raise ValueError("Image size must be a positive integer.")
    if opset < 1:
        raise ValueError("ONNX opset must be a positive integer.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="infection-model-onnx-") as temp_dir:
        temporary_checkpoint = Path(temp_dir) / model_path.name
        shutil.copy2(model_path, temporary_checkpoint)
        model = YOLO(str(temporary_checkpoint), task="classify")
        exported_path = Path(
            model.export(
                format="onnx",
                imgsz=image_size,
                dynamic=False,
                simplify=False,
                opset=opset,
                device="cpu",
            )
        )
        if not exported_path.is_file():
            raise FileNotFoundError(
                f"Ultralytics did not create an ONNX file at {exported_path}"
            )

        with tempfile.NamedTemporaryFile(
            dir=output_path.parent,
            prefix=f".{output_path.stem}-",
            suffix=".onnx",
            delete=False,
        ) as staged_file:
            staged_path = Path(staged_file.name)
        try:
            shutil.copyfile(exported_path, staged_path)
            _sanitize_description(staged_path)
            os.replace(staged_path, output_path)
        finally:
            staged_path.unlink(missing_ok=True)

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help=f"YOLO classification checkpoint (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"ONNX output path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMAGE_SIZE,
        help=f"Square input size (default: {DEFAULT_IMAGE_SIZE})",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=DEFAULT_OPSET,
        help=f"ONNX opset version (default: {DEFAULT_OPSET})",
    )
    args = parser.parse_args()

    output_path = export_model(
        args.model,
        args.output,
        image_size=args.imgsz,
        opset=args.opset,
    )
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Exported ONNX model: {output_path} ({size_mb:.1f} MiB)")


if __name__ == "__main__":
    main()
