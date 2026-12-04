# Inherent

<p align="center">
  <img src="docs/inherent-header.webp" alt="Inherent" width="480">
</p>

Inherent is a small on-device model that scores raw audio in one pass: is this
speech meant for the assistant, and which of 12 intent heads fire? Most stacks
transcribe first (on-device or in the cloud), then run a text classifier or LLM
on every chunk — even when the user was not talking to the assistant. Inherent
collapses gating and intent into one mel→scores step so you can skip ASR and
downstream language work unless the scores say the audio is worth it.

- **Input:** mel spectrogram `[1, T, 128]` float32 (16 kHz mono; resample if needed).
- **Output:** 13 sigmoid scores `[1, 13]` — gate plus intents. Names and order:
  `HEAD_ORDER` in `src/inherent/__init__.py`.
- **Contract:** `contracts/runtime_contract.md` (tensor names, padding, thresholds).

Train in PyTorch; export to ONNX, TFLite/LiteRT, LiteRT-LM, or MLX for the same
weights on phone, browser, and Mac.

## Google Tensor SDK (`~/Downloads`)

Google’s landed **Tensor SDK** notebook + compiler bundle compile portable
TFLite into Pixel EdgeTPU artifacts (G3/G4/G5) and optional PODAI AI Packs.
Nothing to vendor into this repo — open the Downloads copies:

| File | Purpose |
| --- | --- |
| `~/Downloads/LiteRT NPU AOT compilation for Google Tensor.ipynb` | Install SDK, `aot_compile`, export, PODAI pack |
| `~/Downloads/litert_plugin_compiler.tar.gz` | `GOOGLE_TENSOR_SDK_BETA` (contains `liblitert_plugin_compiler.so`) |

Export `inherent.tflite` here first, then substitute that path in the notebook.
Details: `docs/google-tensor-sdk.md` · Android runtime order:
`docs/android-accelerator-backends.md`.

## Quick start

```bash
uv venv && source .venv/bin/activate && uv pip install -e ".[tts,dev]"
PYTHONPATH=src python -c "import inherent; print(inherent.__version__)"
```

**Train + export (production path):**

```bash
PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=src .venv/bin/python -m inherent.scripts.build_recorded \
  --config configs/production.yaml \
  --labels data/recorded_labels.csv \
  --model-group-dir artifacts/model-groups/001 \
  --frontend-model data/audio_frontend.tflite \
  --export-backend litert --export-backend onnx --export-backend mlx \
  --device mps --eval-device cpu
```

Smoke on the bundled example: `--labels data/model_group_001_labels.csv --max-steps 1`.

**Export an existing checkpoint:**

```bash
PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=src .venv/bin/python -m inherent.scripts.export \
  --checkpoint artifacts/model-groups/001/best.pt \
  --config configs/production.yaml \
  --output-dir artifacts/v0.1.0 \
  --backend all
```

Artifacts land under `<output-dir>/{onnx,litert,mlx}/` with metadata sidecars.

## Export backends

| Backend | Where it runs |
| --- | --- |
| ONNX | Desktop, server, browser ([`docs/browser-demo/`](docs/browser-demo/)) |
| TFLite / LiteRT | Android, iOS, embedded Linux |
| LiteRT-LM | LiteRT-LM package when a builder is available |
| MLX | Apple Silicon |

Delegates: `cpu`, `gpu`, `npu`, `tpu`, `qualcomm`, `mediatek`, `intel`,
`google_tensor` (`docs/android-accelerator-backends.md`).

### Latency (~1 s audio, order of magnitude)

Most products **transcribe every chunk**, then classify text (device or cloud).
Inherent **gates on audio first** — one mel→scores pass, no transcript — so
full STT/LLM run only when scores say the utterance is assistant-directed.

```mermaid
xychart-beta
    title "Typical inference latency (ms, midpoint of range)"
    x-axis ["Inherent EdgeTPU", "Inherent MLX", "Inherent GPU", "Inherent CPU", "Inherent PyTorch dev", "STT→intent on-device", "STT→intent cloud"]
    y-axis "ms" 0 --> 500
    bar [2, 2, 3, 6, 80, 200, 500]
```

| | |
| --- | --- |
| Right two bars | STT → intent on **every** chunk (local or cloud), even when not for the assistant |
| Left five bars | **Inherent** single pass (mel → 13 scores); EdgeTPU via Tensor SDK in `~/Downloads` |
| Full ranges | EdgeTPU/MLX 1–3 · GPU 2–5 · ONNX/CPU 3–10 · dev PyTorch 40–120 · on-device STT 80–400 · cloud 250–800 ms |

## Training data

WAV clips (mono, ~16 kHz) plus a labels CSV (`data/labels_template.csv`,
example `data/model_group_001_labels.csv`): 13 binary columns (`isInteresting`
+ 12 intents), `split` in `train` / `eval` / `test`. Aim for many negatives and
hundreds of positives per intent for a production model.

## Using an export

Mel in, not raw WAV (`data/audio_frontend.tflite` or equivalent `[T,128]`).
TFLite/LiteRT: pad to `[1, 3000, 128]`; bind I/O via `runtime_tensor_contract` in
`inherent.metadata.json`. ONNX/Web demo: `docs/browser-demo/`.

## Docs

`docs/google-tensor-sdk.md` · `docs/android-accelerator-backends.md` ·
`contracts/runtime_contract.md`

## Label changes

Edit `HEAD_ORDER` in `src/inherent/__init__.py`, update CSVs, retrain from
scratch — checkpoints are not compatible across label sets.

## Test

```bash
PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=src .venv/bin/python -m pytest
```
