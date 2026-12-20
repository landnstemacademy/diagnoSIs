"""Compare the local classifier checkpoint with its exported ONNX model.

Usage:
    uv run --with onnxruntime python scripts/check_infection_model_parity.py \
        --onnx components/image_classifier/classifier.onnx --self-test
    uv run --with onnxruntime python scripts/check_infection_model_parity.py \
        --onnx components/image_classifier/classifier.onnx --image-dir data/infection_cls/test
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path
from subprocess import PIPE, Popen
from typing import Self

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "yolo11s_infection_cls.pt"
DEFAULT_ONNX = ROOT / "components" / "image_classifier" / "classifier.onnx"
DEFAULT_TOLERANCE = 1e-3
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_NODE_WORKER = """
const readline = require("node:readline");
const { createImageTensorData } = require("./components/image_classifier/preprocess.js");
const input = readline.createInterface({ input: process.stdin });
input.on("line", (line) => {
  try {
    const request = JSON.parse(line);
    const pixels = Buffer.from(request.rgba, "base64");
    const tensor = createImageTensorData(pixels, request.width, request.height);
    const bytes = Buffer.from(tensor.buffer, tensor.byteOffset, tensor.byteLength);
    process.stdout.write(JSON.stringify({ tensor: bytes.toString("base64") }) + "\\n");
  } catch (error) {
    process.stdout.write(JSON.stringify({ error: error.message }) + "\\n");
  }
});
"""


class BrowserPreprocessor:
    """Run the exact JavaScript input preparation used by the Pages component."""

    def __init__(self) -> None:
        self._process = Popen(
            ["node", "-e", _NODE_WORKER],
            cwd=ROOT,
            stdin=PIPE,
            stdout=PIPE,
            stderr=PIPE,
            text=True,
            bufsize=1,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        assert self._process.stdin is not None
        self._process.stdin.close()
        return_code = self._process.wait()
        if return_code:
            error = (
                self._process.stderr.read()
                if self._process.stderr is not None
                else ""
            )
            raise RuntimeError(f"Browser preprocessing worker failed: {error}")

    def __call__(self, image: Image.Image) -> np.ndarray:
        assert self._process.stdin is not None
        assert self._process.stdout is not None
        rgba = image.convert("RGBA")
        request = {
            "width": rgba.width,
            "height": rgba.height,
            "rgba": base64.b64encode(rgba.tobytes()).decode("ascii"),
        }
        self._process.stdin.write(json.dumps(request) + "\n")
        self._process.stdin.flush()
        response = json.loads(self._process.stdout.readline())
        if "error" in response:
            raise RuntimeError(f"Browser preprocessing failed: {response['error']}")
        values = np.frombuffer(base64.b64decode(response["tensor"]), dtype=np.float32)
        if values.size != 3 * 224 * 224:
            raise ValueError(f"Browser preprocessor returned {values.size} values.")
        return values.reshape(1, 3, 224, 224)


def _self_test_images() -> tuple[Image.Image, ...]:
    """Create varied deterministic inputs when private held-out photos aren't available."""
    images = []
    for width, height, background, foreground in (
        (480, 320, (35, 115, 190), (205, 55, 40)),
        (320, 480, (185, 145, 95), (40, 145, 80)),
        (224, 224, (135, 80, 155), (230, 195, 55)),
    ):
        image = Image.new("RGB", (width, height), background)
        draw = ImageDraw.Draw(image)
        draw.ellipse(
            (width // 5, height // 5, width * 4 // 5, height * 4 // 5),
            fill=foreground,
        )
        draw.rectangle(
            (0, height * 3 // 4, width, height),
            fill=tuple((channel + 35) % 256 for channel in background),
        )
        images.append(image)
    return tuple(images)


def compare_predictions(
    checkpoint: YOLO,
    exported: ort.InferenceSession,
    browser_preprocessor: BrowserPreprocessor,
    image: Image.Image,
    label: str,
    *,
    tolerance: float,
) -> float:
    """Require the same class ranking and close probabilities for one image."""
    from utils.image import CONDITION_NAMES

    checkpoint_result = checkpoint.predict(image, imgsz=224, verbose=False)[0]
    checkpoint_names = checkpoint_result.names
    expected_names = tuple(CONDITION_NAMES)
    checkpoint_order = tuple(
        checkpoint_names[index] for index in range(len(expected_names))
    )
    if checkpoint_order != expected_names:
        raise ValueError(
            f"{label}: checkpoint classes do not match browser class order "
            f"{expected_names!r}"
        )

    checkpoint_scores = checkpoint_result.probs.data.cpu().numpy()
    input_tensor = browser_preprocessor(image)
    exported_scores = exported.run(
        None,
        {exported.get_inputs()[0].name: input_tensor},
    )[0][0]
    if checkpoint_scores.shape != exported_scores.shape:
        raise ValueError(
            f"{label}: output dimensions differ: "
            f"{checkpoint_scores.shape} != {exported_scores.shape}"
        )

    checkpoint_ranking = np.argsort(checkpoint_scores)[::-1]
    exported_ranking = np.argsort(exported_scores)[::-1]
    if not np.array_equal(checkpoint_ranking, exported_ranking):
        raise ValueError(
            f"{label}: class ranking differs: "
            f"{checkpoint_ranking.tolist()} != {exported_ranking.tolist()}"
        )

    max_difference = float(np.max(np.abs(checkpoint_scores - exported_scores)))
    if max_difference > tolerance:
        raise ValueError(
            f"{label}: maximum score difference {max_difference:.6g} "
            f"exceeds tolerance {tolerance:.6g}"
        )
    top_class = checkpoint_names[int(checkpoint_ranking[0])]
    print(f"{label}: ranking matched ({top_class}); max score delta {max_difference:.3g}")
    return max_difference


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    parser.add_argument(
        "--image",
        type=Path,
        action="append",
        default=[],
        help="Image to compare; may be supplied more than once.",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        help="Recursively compare image files in a directory, such as a held-out test split.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Also compare deterministic synthetic images.",
    )
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(f"Checkpoint not found: {args.model}")
    if not args.onnx.is_file():
        parser.error(f"ONNX model not found: {args.onnx}")
    if args.tolerance < 0:
        parser.error("--tolerance must be non-negative.")
    image_paths = list(args.image)
    if args.image_dir is not None:
        if not args.image_dir.is_dir():
            parser.error(f"Image directory not found: {args.image_dir}")
        image_paths.extend(
            sorted(
                path
                for path in args.image_dir.rglob("*")
                if path.is_file()
                and path.suffix.casefold()
                in {".bmp", ".jpeg", ".jpg", ".png", ".webp"}
            )
        )
    if not image_paths and not args.self_test:
        parser.error("Supply --image, --image-dir, or select --self-test.")
    for image_path in image_paths:
        if not image_path.is_file():
            parser.error(f"Image not found: {image_path}")

    checkpoint = YOLO(str(args.model), task="classify")
    exported = ort.InferenceSession(
        str(args.onnx),
        providers=["CPUExecutionProvider"],
    )
    from utils.image import load_image

    samples = [
        (load_image(path.read_bytes()), str(path))
        for path in image_paths
    ]
    if args.self_test:
        samples.extend(
            (image, f"synthetic-{index}")
            for index, image in enumerate(_self_test_images(), start=1)
        )

    with BrowserPreprocessor() as browser_preprocessor:
        for image, label in samples:
            compare_predictions(
                checkpoint,
                exported,
                browser_preprocessor,
                image,
                label,
                tolerance=args.tolerance,
            )


if __name__ == "__main__":
    main()
