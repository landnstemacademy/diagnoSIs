"""Build the file list mounted into the GitHub Pages stlite runtime."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    site_root = Path(sys.argv[1] if len(sys.argv) > 1 else "_site")
    file_paths = {
        "streamlit_app.py",
        "consolidated_health_data.json",
        "data/knowledge_graph.json",
    }
    for folder in ("components", "utils", "data", "models"):
        directory = site_root / folder
        if not directory.exists():
            continue
        for path in directory.rglob("*"):
            if path.is_file() and path.suffix in {
                ".py",
                ".json",
                ".html",
                ".js",
                ".onnx",
            }:
                file_paths.add(path.relative_to(site_root).as_posix())

    manifest_path = site_root / "stlite-files.json"
    manifest_path.write_text(
        json.dumps(sorted(file_paths), separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
