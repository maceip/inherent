<p align="center">
  <img src="docs/assets/readme/inherent-wipeout-banner.jpg" alt="INHERENT — On-Device Single-Pass Audio Intent Router" width="100%">
</p>

# Inherent

**Drop-in, single-pass on-device audio gating and 13-head intent routing — with a live WebGPU/WASM model debugger.**

[**Try the Live Browser Inspector → https://maceip.github.io/inherent/**](https://maceip.github.io/inherent/)

---

## The Problem

If you are building a voice assistant, wearable, or always-listening mobile feature, the default architecture is painfully slow and wasteful:

1. Capture an audio chunk.
2. Run a full speech-to-text model (or stream it to a cloud API) just to produce a transcript.
3. Send that transcript to an LLM or text classifier to figure out if the user was even talking to your app — and what they wanted.

You end up paying **250–800 ms** of latency, burning battery, and burning API tokens on every cough, TV commercial, and side conversation in the room. Users feel that lag immediately.

## What Inherent Does

**Inherent is not a toy benchmark.** It is a production training, quantization, export, and debugging pipeline for a compact **SmallConformer** model that you drop directly into your **Android, iOS/macOS, desktop, or web app** as a fast audio front door.

In **one forward pass (~1–12 ms)** directly over a 16 kHz mel-spectrogram — **before any transcript exists** — Inherent outputs 13 calibrated scores (`0.00–1.00`):

- **1 Gate Head (`isInteresting`)** — *"Is this speech actually addressed to the assistant?"*
- **12 Intent Heads** — `AddToList`, `TermSearchQuery`, `PhotoQuery`, `CalendarEvent`, `CreateDoc`, `PersonContext`, `EventContext`, `DeepResearch`, `Insight`, `BrowsingAgent`, `CallingAgent`, `StartTimer` (exact contract in `HEAD_ORDER` inside [`src/inherent/__init__.py`](src/inherent/__init__.py)).

Only wake up your heavy ASR + LLM stack when Inherent's gate and intent scores cross your calibrated thresholds.

---

## Live Browser Debugger & Model Lab

Single-pass audio routing without a transcript is hard to get right — when a muffled recording misses threshold or background noise false-triggers, a black-box score isn't enough. Inherent ships with a static, zero-server browser inspector at [**maceip.github.io/inherent**](https://maceip.github.io/inherent/) running the real exported `inherent.onnx` model locally via WebGPU/WASM:

<p align="center">
  <img src="docs/assets/readme/01-launch-settings.png" alt="Inherent launch view — Interactive Demo, Debug Live Mic & Audio, and Model Lab" width="100%">
  <br>
  <em>Three local workspaces running 100% in-browser via ONNX Runtime Web (WebGPU/WASM) with zero cloud uploads.</em>
</p>

<p align="center">
  <img src="docs/assets/readme/02-intents-lattice.png" alt="Live 13-head ONNX intent routing grid and branching timeline lattice" width="100%">
  <br>
  <em>Live 13-head ONNX intent routing: active heads ranked against calibrated thresholds alongside the streaming intent-branching lattice.</em>
</p>

<p align="center">
  <img src="docs/assets/readme/03-encoder-model-lab.png" alt="Model Lab inspecting Conformer Block 01 MHSA attention arcs, Depthwise Conv1D, and Macaron Residual Flow" width="100%">
  <br>
  <em>Model Lab: inspect live internal SmallConformer Blocks 01–06 — Multi-Head Self-Attention arcs (H1–H4), K=31 Depthwise Conv1D activations, and Macaron Residual Flow L2 norms.</em>
</p>

---

## Why Single-Pass Matters (Latency Comparison)

For one ~1 second audio window (mel shape `[1, ~100, 128]`) on commodity hardware. These are order-of-magnitude estimates, not measured benchmarks — your numbers will vary with chip, batch size, and quantization.

| Path | Typical latency |
| --- | --- |
| Inherent → LiteRT NPU / Google Tensor TPU path | ~1–3 ms |
| Inherent → MLX on Apple Silicon (M1/M2/M3) | ~1–3 ms |
| Inherent → LiteRT GPU delegate (Adreno, Mali, Apple GPU) | ~2–5 ms |
| Inherent → ONNX Runtime on desktop CPU | ~3–8 ms |
| Inherent → LiteRT CPU delegate (XNNPACK on mobile) | ~4–10 ms |
| Inherent → ONNX Runtime Web (WebGPU) | ~5–12 ms |
| Same single-pass model, un-optimized PyTorch on CPU | ~40–120 ms |
| On-device speech-to-text → text intent classifier | ~80–400 ms |
| Cloud speech-to-text plus an intent classifier | ~250–800 ms |

The bottom two rows are the standard two-pass baseline (Whisper-tiny / Moonshine / cloud STT → text classifier). Inherent collapses gating and intent classification into a single audio pass, cutting out the transcription bottleneck entirely when speech isn't meant for the assistant.

---

## Where You Drop It In (Supported Backends)

Train once in PyTorch, then export the exact same weights to the runtime your product ships on:

- **Android & Edge (`TFLite / LiteRT`)** — Drop `inherent.tflite` + `inherent.metadata.json` into your Android app with delegate selection (`cpu`, `gpu`, `npu`, `tpu`, plus named targets `qualcomm`, `mediatek`, `intel`, `google_tensor`). See [`docs/android-accelerator-backends.md`](docs/android-accelerator-backends.md).
- **LiteRT-LM** — Same LiteRT runtime with the delegate choice baked into the package when an external builder is available.
- **Apple Silicon (`MLX`)** — Native export for macOS, iPhone, and iPad.
- **Browser & Desktop (`ONNX`)** — Runs in ONNX Runtime on desktop/server and directly in the browser via ONNX Runtime Web (WebGPU or WASM), powering [`https://maceip.github.io/inherent/`](https://maceip.github.io/inherent/).

**Runtime Tensor Contract:**
- **Input:** `mel_spectrogram`, `float32`, shape `[1, T, 128]` (16 kHz mono audio, 20 ms hop; TFLite/LiteRT uses fixed `[1, 3000, 128]` zero-padded windows).
- **Output:** `intent_output`, `float32`, shape `[1, 13]` sigmoid probabilities in `HEAD_ORDER`. Full contract at [`contracts/runtime_contract.md`](contracts/runtime_contract.md).

---

## Drop-In Inference Example (Python / ONNX)

The repo ships `data/audio_frontend.tflite` (the exact 128-bin mel frontend used during training) so you can go end-to-end from a 16 kHz mono WAV to calibrated intent triggers:

```python
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort

from inherent import HEAD_ORDER, THRESHOLD_KEYS
from inherent.features.frontend import AudioFrontend

metadata = json.loads(Path("artifacts/v0.1.0/inherent.metadata.json").read_text())
thresholds = metadata["default_thresholds"]

# 1. Raw 16 kHz mono WAV -> mel-spectrogram, shape [1, T, 128]
frontend = AudioFrontend("data/audio_frontend.tflite")
mel = frontend.wav_to_mel("some_clip.wav")[np.newaxis].astype(np.float32)

# 2. Single-pass mel -> 13 sigmoid scores
session = ort.InferenceSession("artifacts/v0.1.0/onnx/inherent.onnx")
scores = session.run(None, {"mel_spectrogram": mel})[0][0]

# 3. Gate & route using calibrated metadata thresholds
for name, key, score in zip(HEAD_ORDER, THRESHOLD_KEYS, scores):
    if score >= thresholds[key]:
        print(f"{name}: {score:.2f}")
```

On Android/iOS, bind the tensor names listed in `runtime_tensor_contract` inside `inherent.metadata.json` and read `default_thresholds` from the sidecar rather than hard-coding thresholds in app code.

---

## Install & Train Your Own Model

```bash
uv venv
source .venv/bin/activate
uv pip install -e ".[tts,dev]"
PYTHONPATH=src python -c "import inherent; print(inherent.__version__, inherent.HEAD_ORDER)"
```

### Training Data Format

Prepare 16 kHz mono WAV utterances (0.3–10 s) and a labels CSV (`data/labels_template.csv` is blank; `data/model_group_001_labels.csv` is a working example):

```text
audio_path, transcript, speaker_id, session_id, device, environment,
source, duration_s, split,
isInteresting,
hasAddToListIntent, hasTermSearchQuery, hasPhotoQuery, hasCalendarEvent,
hasCreateDocIntent, hasPersonContext, hasEventContext, hasDeepResearchIntent,
hasInsightIntent, hasBrowsingAgentIntent, hasCallingAgentIntent,
hasStartTimerIntent
```

Aim for ~50% negatives (background noise and unrelated speech) and at least a few hundred positives per intent head.

### Train, Calibrate & Export End-to-End

```bash
PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=src .venv/bin/python -m inherent.scripts.build_recorded \
  --config configs/production.yaml \
  --labels data/recorded_labels.csv \
  --model-group-dir artifacts/model-groups/001 \
  --frontend-model data/audio_frontend.tflite \
  --export-backend litert \
  --export-backend onnx \
  --export-backend mlx \
  --device mps \
  --eval-device cpu
```

Export an existing checkpoint to all backends:

```bash
PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=src .venv/bin/python -m inherent.scripts.export \
  --checkpoint artifacts/model-groups/001/best.pt \
  --config configs/production.yaml \
  --output-dir artifacts/v0.1.0 \
  --backend all
```

### Approximate Wall Time for a Production Run

Numbers from a real v0 run (146k mels, 100k steps, single L4 GPU box).

| Stage | Wall time |
| --- | --- |
| Mel materialization (146,032 mels through `audio_frontend.tflite`, CPU-bound) | ~115 min |
| Model training (100,000 steps, batch 32, L4 GPU, `num_workers=0`) | ~7h |

### Parity, Fixture Calibration & Threshold Tuning

Check checkpoint-vs-TFLite parity before shipping quantized mobile artifacts:

```bash
PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=src .venv/bin/python -m inherent.eval.parity \
  --checkpoint artifacts/fixture-quality/runtime-static-run/best.pt \
  --tflite-model artifacts/fixture-quality/runtime-static-export/inherent.tflite \
  --mel-manifest artifacts/fixture-quality/mels_manifest.csv \
  --json-out artifacts/fixture-quality/runtime-static-export/reports/parity.json
```

Calibrate per-head thresholds on held-out eval data:

```bash
PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=src .venv/bin/python -m inherent.eval.thresholds \
  --tflite-model artifacts/quality/inherent.tflite \
  --mel-manifest data/quality_eval_manifest.csv \
  --json-out artifacts/quality/reports/thresholds.json \
  --metadata-in artifacts/quality/inherent.metadata.json
```

### Changing the 13 Labels

Edit `HEAD_ORDER` in [`src/inherent/__init__.py`](src/inherent/__init__.py), update your labels CSV to match, and retrain from scratch (checkpoints are tied to head order).

---

## Test

```bash
PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=src .venv/bin/python -m pytest
```
