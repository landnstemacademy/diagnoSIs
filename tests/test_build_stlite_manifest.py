import json
import sys
from pathlib import Path

from scripts.build_stlite_manifest import main


def test_stlite_manifest_includes_onnx_component_asset(
    tmp_path: Path, monkeypatch
) -> None:
    component_dir = tmp_path / "components" / "image_classifier"
    component_dir.mkdir(parents=True)
    (component_dir / "index.html").write_text("<html></html>")
    (component_dir / "classifier.onnx").write_bytes(b"onnx")
    (component_dir / "unused.pt").write_bytes(b"pytorch")
    (tmp_path / "streamlit_app.py").write_text("")

    monkeypatch.setattr(sys, "argv", ["build_stlite_manifest.py", str(tmp_path)])

    main()

    paths = json.loads((tmp_path / "stlite-files.json").read_text())
    assert "components/image_classifier/index.html" in paths
    assert "components/image_classifier/classifier.onnx" in paths
    assert "components/image_classifier/unused.pt" not in paths
