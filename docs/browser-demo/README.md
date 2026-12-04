# Inherent Conformer Inspector (GitHub Pages)

The GitHub Pages site is served directly from the repository's `docs/` root
(`docs/index.html`) with built assets in `docs/inspector-assets/`. The legacy
`/browser-demo/` URL keeps `docs/browser-demo/index.html` as a redirect back to
`../`.

The page renders the 4-tab **Conformer ASR & Intermediate Layer Telemetry
Inspector** (built from `frontend/`):

1. **End-to-End Audio Flow Inspector**: Raw waveform, 80-bin Log-Mel
   spectrogram, MHSA arcs + Conv1D activations, aligned BPE tokens, and floating
   8×8 `LIVE TENSOR & WEIGHT MATRIX`.
2. **Stage 1: 80-Bin Log-Mel & 4x Conv2D Subsampling**: High-density 2D
   pixel-grid Log-Mel canvas, glowing cyan 40ms subsampled blocks, and floating
   8×10 `CONV2D SUBSAMPLING KERNEL`.
3. **Block 01–16: Multi-Head Self-Attention & Depthwise Conv1D**: Dark-slate
   MHSA waves, K=31 Depthwise Conv1D GLU waveform, and floating `MACARON
   RESIDUAL FLOW` card.
4. **Output: Log-Softmax CTC Spikes & BPE Subword Lattice**: Green BPE pills,
   CTC spikes over `<blk>` baseline, interactive beam search lattice DAG, and
   ranked beam hypotheses sidebar.

## Browser backend support

Of the export backends currently registered by `inherent`, only ONNX is
directly browser-runnable in this repository:

| Export backend | Browser support | Notes |
| --- | --- | --- |
| `onnx` | Yes | Runs with ONNX Runtime Web. The page tries WebGPU first when available and falls back to WASM. |
| `tflite` / `litert` | No direct Pages path | These artifacts target native/mobile LiteRT/TFLite interpreters. |
| `litertlm` | No | LiteRT-LM packages are for the LiteRT-LM runtime, not static web pages. |
| `mlx` | No | MLX packages target Apple Silicon runtimes. |

## Bundled artifacts & rebuilding Pages

The site loads:

- `docs/assets/inherent.onnx`
- `docs/assets/inherent.onnx.metadata.json`

To rebuild `docs/index.html` and `docs/inspector-assets/` after editing
`frontend/`:

```bash
npm --prefix frontend run build:pages
```

Microphone access requires HTTPS or `localhost`, which GitHub Pages provides.
