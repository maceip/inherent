"""End-to-end automated verification of the published GitHub Pages ONNX model and presets.

Runs the exact browser 128-bin Log-Mel frontend + `docs/assets/inherent.onnx` via
`onnxruntime` against the published preset WAV files to verify:
1. All 5 observable Conformer outputs are exported and finite.
2. Real speech intent routing separates Calendar Hit, Muffled Calendar Fail, and Timer Hit
   (including at quiet 0.15x microphone gain).
3. Published JS/CSS bundles include the cache-busted ONNX fetch, Mute button, and tab labels.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import wave

import numpy as np
import onnxruntime as ort

from inherent import HEAD_ORDER

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "docs"
ONNX_PATH = DOCS_DIR / "assets" / "inherent.onnx"
META_PATH = DOCS_DIR / "assets" / "inherent.onnx.metadata.json"
PRESETS_DIR = DOCS_DIR / "presets"


def _load_wav_16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


def _browser_mel_128(pcm16k: np.ndarray) -> np.ndarray:
    """Exact mirror of frontend/src/dsp/onnxRuntime.ts buildOnnxMelTensor."""
    sr, hop, win, nfft, nmel = 16000, 320, 400, 512, 128
    hann = (0.5 - 0.5 * np.cos((2.0 * np.pi * np.arange(win)) / (win - 1))).astype(np.float32)
    h2m = lambda h: 2595.0 * math.log10(1.0 + h / 700.0)
    m2h = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    min_m, max_m = h2m(20.0), h2m(sr / 2.0)
    fft_bins = [
        min(nfft // 2, int(((nfft + 1) * m2h(min_m + (i / (nmel + 1)) * (max_m - min_m))) / sr))
        for i in range(nmel + 2)
    ]
    raw_frames = max(4, math.ceil(len(pcm16k) / hop))
    target_frames = min(400, math.ceil(raw_frames / 4) * 4)
    actual_frames = min(target_frames, raw_frames)
    out = np.full((target_frames, nmel), -12.0, dtype=np.float32)

    for f in range(actual_frames):
        seg = np.zeros(nfft, dtype=np.float32)
        chunk = pcm16k[f * hop : f * hop + win]
        seg[: len(chunk)] = chunk * hann[: len(chunk)]
        spec = (np.abs(np.fft.rfft(seg)) ** 2) / nfft
        for b in range(1, nmel + 1):
            left = fft_bins[b - 1]
            center = max(fft_bins[b], left + 1)
            right = max(fft_bins[b + 1], center + 1)
            weights = np.array(
                [(k - left) / (center - left) if k < center else (right - k) / (right - center) for k in range(left, right)],
                dtype=np.float32,
            )
            out[f, b - 1] = math.log(float(np.dot(spec[left:right], np.maximum(0.0, weights))) + 1e-8)
    return out


def test_published_observable_onnx_exposes_all_tensors_and_classifies_presets():
    assert ONNX_PATH.is_file()
    meta = json.loads(META_PATH.read_text())
    assert meta["config"]["export"]["dynamic_time_axis"] is True

    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs()]
    assert out_names == [
        "intent_output",
        "subsampled_frames",
        "block_mhsa_weights",
        "block_conv1d_activations",
        "block_macaron_norms",
    ]

    def run_wav(wav_path: Path, gain: float = 1.0) -> tuple[dict[str, float], list[np.ndarray]]:
        pcm = _load_wav_16k(wav_path) * gain
        mel = _browser_mel_128(pcm)[np.newaxis, :, :]
        outputs = sess.run(None, {"mel_spectrogram": mel})
        for arr in outputs:
            assert np.all(np.isfinite(arr))
        probs = 1.0 / (1.0 + np.exp(-outputs[0][0]))
        return {h: float(p) for h, p in zip(HEAD_ORDER, probs, strict=True)}, outputs

    cal_scores, cal_outs = run_wav(PRESETS_DIR / "01_calendar_hit.wav")
    assert cal_scores["isInteresting"] >= 0.70
    assert cal_scores["hasCalendarEvent"] >= 0.60
    # Verify intermediate shapes: 6 blocks, 4 heads, hidden=256
    assert cal_outs[1].shape[2] == 256
    assert cal_outs[2].shape[0] == 6 and cal_outs[2].shape[2] == 4
    assert cal_outs[4].shape[-1] == 4

    # Quiet mic-level gain must still recognize CalendarEvent
    quiet_cal_scores, _ = run_wav(PRESETS_DIR / "01_calendar_hit.wav", gain=0.15)
    assert quiet_cal_scores["isInteresting"] >= 0.65
    assert quiet_cal_scores["hasCalendarEvent"] >= 0.55

    # Muffled/noisy degradation must drop CalendarEvent cleanly
    fail_scores, _ = run_wav(PRESETS_DIR / "03_calendar_muffled_fail.wav")
    assert fail_scores["hasCalendarEvent"] <= 0.25

    # Clean timer utterance must fire StartTimer
    timer_scores, _ = run_wav(PRESETS_DIR / "04_timer_hit.wav")
    assert timer_scores["isInteresting"] >= 0.70
    assert timer_scores["hasStartTimerIntent"] >= 0.65


def test_published_presets_manifest_and_ui_bundle_contracts():
    manifest = json.loads((PRESETS_DIR / "manifest.json").read_text())
    assert len(manifest) == 4
    for item in manifest:
        wav_rel = item["audioUrl"].removeprefix("./")
        assert (DOCS_DIR / wav_rel).is_file()

    js_bundles = list((DOCS_DIR / "inspector-assets").glob("*.js"))
    assert len(js_bundles) == 1
    bundle_js = js_bundles[0].read_text()
    for label in ("Overview", "Spectrogram", "Encoder", "Intents"):
        assert label in bundle_js
    assert "transport-mute-btn" in bundle_js
    assert "training_hash" in bundle_js
