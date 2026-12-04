# Android Accelerator Backends

This repo should produce one portable runtime model first:

- `inherent.tflite`
- input `mel_spectrogram`, `float32`, `[1, 3000, 128]`
- output `intent_output`, `float32`, `[1, 13]`
- standard TFLite/LiteRT ops only, no recovered DarwiNN custom op
- release default: float16 TFLite until int8 passes the same parity and quality
  gates; int8 is a performance optimization, not the quality baseline

That artifact is the source for every Android backend. The recovered
`audio_gatekeeper_edgetpu.tflite` is useful as a teacher and reference, but it is
not the public deployment path for Inherent because it is already a compiled
Pixel/DarwiNN custom-op artifact.

## Google Tensor SDK (Pixel AOT)

For Pixel EdgeTPU compiles and Play On-Device AI (PODAI) delivery, use the
**Google Tensor SDK** workflow documented in `docs/google-tensor-sdk.md`.

Local copies (not in git):

- `~/Downloads/LiteRT NPU AOT compilation for Google Tensor.ipynb`
- `~/Downloads/litert_plugin_compiler.tar.gz` → `GOOGLE_TENSOR_SDK_BETA`

Flow: export `inherent.tflite` → `ai_edge_litert.aot.aot_compile` → per-SoC
`.tflite` files and optional AI Pack → Android/PODAI integration.

## Runtime tree

1. **CPU baseline** — LiteRT/TFLite Interpreter or `CompiledModel` CPU. Always
   ship and validate first.

2. **Generic NPU** — LiteRT `CompiledModel` with `kLiteRtHwAcceleratorNpu`,
   compiler cache under app files dir, JIT on device before AOT. Vendors:
   Qualcomm, MediaTek, Intel OpenVINO, experimental Google Tensor.

3. **Pixel / Google Tensor EdgeTPU** — Tensor ML SDK + AOT artifacts from the
   notebook above; treat `tpu` / `google_tensor` as this path, not recovered
   DarwiNN. Keep CPU fallback from `*_fallback.tflite`.

4. **GPU** — middle tier when NPU is missing or rejects the graph. Not a release
   blocker.

## Export delegates

`export.delegates`: `cpu`, `gpu`, `npu`, `tpu`, `qualcomm`, `mediatek`, `intel`,
`google_tensor`, `all`. Named NPU targets are packaging/CI intent; runtime class
is LiteRT NPU unless noted for Tensor EdgeTPU.

## Build order

1. Fixed-shape TFLite contract green in Python export tests.
2. `inherent.eval.fixture_quality` on exported TFLite with `training.padding:
   runtime_static`. On mismatch, run `inherent-parity` before retraining.
3. App `CompiledModel` priority: `google_tensor` / `npu` → `gpu` → `cpu`.
4. JIT smoke on Pixel and a non-Pixel device (load, first inference, cache, shape).
5. **AOT** on Linux x86_64 AVX only — not Apple Silicon hosts.
6. Store compiled artifacts outside git unless storage policy changes.

## References

- `docs/google-tensor-sdk.md` — notebook, tarball, APIs, Inherent wiring
- [LiteRT Android](https://ai.google.dev/edge/litert/android)
- [LiteRT NPU](https://ai.google.dev/edge/litert/next/npu)
- [Tensor ML SDK](https://ai.google.dev/edge/litert/next/tensor_ml_sdk)
- [Qualcomm](https://ai.google.dev/edge/litert/next/qualcomm) · [MediaTek](https://ai.google.dev/edge/litert/next/mediatek) · [Intel](https://ai.google.dev/edge/litert/next/intel)
- [Play on-device AI](https://developer.android.com/google/play/on-device-ai)
