# Google Tensor SDK (LiteRT EdgeTPU AOT)

Also referred to as the landed **Tensor SDK** notebook/toolchain in
`~/Downloads` (not vendored in this repo).

Google’s **Google Tensor SDK** compiles a portable LiteRT/TFLite model into
per-SoC EdgeTPU artifacts for Pixel devices (Tensor G3/G4/G5), plus a CPU/GPU
fallback. Pair that with **Play On-Device AI (PODAI)** so the right compiled
binary reaches each phone without hard-coding SoC at build time.

Official walkthrough (local Jupyter, May 2026):

| Artifact | Location |
| --- | --- |
| Notebook | `~/Downloads/LiteRT NPU AOT compilation for Google Tensor.ipynb` |
| Plugin compiler (required) | `~/Downloads/litert_plugin_compiler.tar.gz` → contains `google_tensor_ml_sdk/liblitert_plugin_compiler.so` |

General multi-vendor AOT tutorial (Colab): [LiteRT AOT Compilation Tutorial](https://colab.research.google.com/github/google-ai-edge/litert-samples/blob/main/compiled_model_api/colab/LiteRT_AOT_Compilation_Tutorial.ipynb).

## Tooling the notebook installs

```text
GOOGLE_TENSOR_SDK_BETA=/path/to/litert_plugin_compiler.tar.gz   # use ~/Downloads/litert_plugin_compiler.tar.gz

pip install ai-edge-litert-sdk-google-tensor==2.1.5
pip install ai-edge-litert-nightly==2.2.0.dev20260518
```

On Colab only: uninstall the preinstalled `tensorflow` and `ai-edge-litert` before installing the packages above.

## Core Python APIs

```python
from ai_edge_litert.aot import aot_compile as aot_lib
from ai_edge_litert.aot.ai_pack import export_lib as ai_pack_export
from ai_edge_litert.aot.vendors.google_tensor import target as gt_target
from ai_edge_litert.compiled_model import CompiledModel
```

| Step | API | Output |
| --- | --- | --- |
| Compile all Tensor SoCs | `aot_lib.aot_compile(tflite_path, keep_going=True)` | G3/G4/G5 + fallback |
| Compile one SoC | `aot_lib.aot_compile(tflite_path, target=[gt_target.Target(gt_target.SocModel.TENSOR_G5)], …)` | Selected targets only |
| Write flat files | `compiled_models.export(work_dir, model_name="…")` | `*_fallback.tflite`, `*_Google_Tensor_G*.tflite` |
| PODAI AI Pack | `ai_pack_export.export(compiled_models, ai_pack_dir, pack_name, litert_model_name)` | SoC-targeted pack tree |
| Smoke test | `CompiledModel.from_file(path)` | CPU fallback or compiled artifact |

Optional Google Tensor flags (example): `google_tensor_truncation_type="half"` on `aot_compile`.

## Using this with Inherent

1. Export the portable artifact first (CPU-validated):

   ```bash
   PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=src .venv/bin/python -m inherent.scripts.export \
     --checkpoint artifacts/model-groups/001/best.pt \
     --config configs/production.yaml \
     --output-dir artifacts/v0.1.0 \
     --backend litert
   ```

2. Point `GOOGLE_TENSOR_SDK_BETA` at `~/Downloads/litert_plugin_compiler.tar.gz`, run the notebook cells (or an equivalent script) with `inherent.tflite` instead of the MediaPipe selfie model.

3. Ship the **fallback** `.tflite` for non-Pixel / failed compile paths; ship SoC-specific compiles or the **AI Pack** through PODAI for Pixel.

Inherent’s export metadata still records `google_tensor` / `tpu` delegate intent; this SDK is how those artifacts are produced after `inherent.tflite` exists. See also `docs/android-accelerator-backends.md` for runtime priority (`google_tensor` → `gpu` → `cpu`).

## Platform notes

- **AOT compiler host:** Linux x86_64 with AVX (or CI). Apple Silicon hosts are not supported for vendor AOT binaries; use a remote Linux box or the notebook on x86_64.
- **Runtime validation:** Physical Pixel (or Tensor-capable device) for EdgeTPU compiles; CPU fallback can be checked on any machine with `CompiledModel`.
- **Other NPUs:** Qualcomm / MediaTek / Intel use the same `ai_edge_litert.aot` stack with different `target` modules; the Google Tensor notebook is Pixel-specific. Local experiments under `~/Downloads/cosmo-dev/litert_aot_bert_work/` are exploratory and not the release path for Inherent.

## References

- [LiteRT Android](https://ai.google.dev/edge/litert/android)
- [LiteRT NPU](https://ai.google.dev/edge/litert/next/npu)
- [Tensor ML SDK (experimental)](https://ai.google.dev/edge/litert/next/tensor_ml_sdk)
- [Play on-device AI](https://developer.android.com/google/play/on-device-ai)
- [LiteRT image segmentation samples (PODAI Android follow-on)](https://github.com/google-ai-edge/litert-samples/tree/main/v2/image_segmentation)
