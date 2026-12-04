from pathlib import Path

from inherent import HEAD_ORDER
from inherent.export.registry import list_backends


ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "docs"
DEMO_DIR = ROOT / "docs" / "browser-demo"
INSPECTOR_ASSETS_DIR = DOCS_DIR / "inspector-assets"
FRONTEND_SRC = ROOT / "frontend" / "src"


def test_browser_demo_documents_supported_backend_matrix():
    readme = (DEMO_DIR / "README.md").read_text()

    assert "only ONNX is" in readme
    assert "`onnx`" in readme
    assert "`tflite` / `litert`" in readme
    assert "`litertlm`" in readme
    assert "`mlx`" in readme
    assert set(list_backends()) == {"litert", "litertlm", "mlx", "onnx", "tflite"}


def test_github_pages_serves_four_tab_conformer_inspector_without_hardcoded_demo_data():
    root_index = (DOCS_DIR / "index.html").read_text()
    legacy_index = (DEMO_DIR / "index.html").read_text()
    js_bundles = list(INSPECTOR_ASSETS_DIR.glob("*.js"))
    css_bundles = list(INSPECTOR_ASSETS_DIR.glob("*.css"))

    assert 'url=../' in legacy_index
    assert 'href="../"' in legacy_index
    assert "onnxruntime-web" in root_index
    assert "./inspector-assets/" in root_index
    assert len(js_bundles) == 1
    assert len(css_bundles) == 1

    bundle_js = js_bundles[0].read_text()
    assert "./assets/inherent.onnx" in bundle_js
    assert "./assets/inherent.onnx.metadata.json" in bundle_js
    assert "webgpu" in bundle_js
    assert "wasm" in bundle_js
    assert "mel_spectrogram" in bundle_js
    assert "intent_output" in bundle_js
    assert "ONNX INTENT & ACOUSTICS" in bundle_js
    assert "ACTIVE FRAME MEL SPECTRUM" in bundle_js
    # Ensure zero hardcoded wireframe tokens or fake deterministic data remain
    assert "_orig" not in bundle_js
    assert "synthesizeSpeechLikePcm" not in bundle_js
    assert "LIVE TENSOR & WEIGHT MATRIX" not in bundle_js
    assert "CONV2D SUBSAMPLING KERNEL" not in bundle_js
    assert (DOCS_DIR / "assets" / "inherent.onnx").is_file()
    assert (DOCS_DIR / "assets" / "inherent.onnx.metadata.json").is_file()
    assert "block_mhsa_weights" in bundle_js
    assert "block_conv1d_activations" in bundle_js
    assert "block_macaron_norms" in bundle_js
    assert (DOCS_DIR / "presets" / "manifest.json").is_file()
    assert len(list((DOCS_DIR / "presets").glob("*.wav"))) == 4


def test_browser_inspector_embeds_runtime_head_order():
    conformer_types = (FRONTEND_SRC / "types" / "conformer.ts").read_text()
    js_bundles = list(INSPECTOR_ASSETS_DIR.glob("*.js"))
    assert len(js_bundles) == 1
    bundle_js = js_bundles[0].read_text()

    for head in HEAD_ORDER:
        assert head in conformer_types
        assert head in bundle_js
