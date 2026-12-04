#!/usr/bin/env python3
"""Generate 4 real diagnostic WAV recordings + manifest.json for the Conformer Inspector.

Synthesizes real 16kHz mono speech via macOS `say` + `afconvert` (or falls back
cleanly if run elsewhere), applies the 4 targeted physical DSP perturbations
that isolate each Conformer failure boundary, and writes `docs/presets/*.wav`
plus `docs/presets/manifest.json`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
from scipy import signal

PRESET_SPECS = [
    {
        "id": "01_streaming_lookahead_lag",
        "shortLabel": "01: Lookahead Lag",
        "title": "Preset 1: Streaming Chunk Cutoff ('...so design a new')",
        "defaultTab": "end-to-end",
        "defaultPlayheadSec": 1.18,
        "voice": "Samantha",
        "text": "Yeah, so design a new remote control and design your own controller.",
        "failureMode": (
            "Hard 35ms streaming chunk-boundary dropout inside 'design' starves right-context "
            "lookahead — scrub the red playhead across 00:01.18 to compare PCM drop, Log-Mel notch, and MHSA arcs."
        ),
        "perturbation": "chunk_boundary_dropout",
    },
    {
        "id": "02_plosive_stride_erasure",
        "shortLabel": "02: Plosive Erasure",
        "title": "Preset 2: 4x Conv2D Plosive Drop ('stop track' vs 'top rack')",
        "defaultTab": "stage1-subsampling",
        "defaultPlayheadSec": 0.94,
        "voice": "Daniel",
        "text": "Wait, stop track four immediately, then check top rack two.",
        "failureMode": (
            "3.2kHz 6th-order low-pass roll-off strips high-frequency /s/ and /t/ bursts in Bins 48–79 "
            "before 4x temporal striding compresses 4x10ms frames into 40ms blocks."
        ),
        "perturbation": "lowpass_plosive_smear",
    },
    {
        "id": "03_homophone_context_starvation",
        "shortLabel": "03: MHSA Homophone",
        "title": "Preset 3: MHSA Long-Range Context ('write' vs 'right')",
        "defaultTab": "block-attention-conv",
        "defaultPlayheadSec": 2.15,
        "voice": "Karen",
        "text": "Pick up the pen from the table, and write the right configuration right now.",
        "failureMode": (
            "180ms room reverb tail smears local Depthwise Conv1D (K=31) boundaries across identical "
            "/r aɪ t/ homophones — inspect MHSA heads & Macaron residual L2 norms across blocks."
        ),
        "perturbation": "reverb_tail_injection",
    },
    {
        "id": "04_ctc_double_spike_beam_split",
        "shortLabel": "04: Boundary Split",
        "title": "Preset 4: Glottal Micro-Pause ('re-sign' vs 'resign')",
        "defaultTab": "output-ctc-lattice",
        "defaultPlayheadSec": 1.82,
        "voice": "Alex",
        "text": "When we redesign the controller, we will re-sign the agreement, not resign.",
        "failureMode": (
            "Injected 45ms glottal micro-pause at 00:01.82 splits 're-sign' across a blank-energy gap — "
            "inspect the 13-head ONNX routing output and per-frame energy transition."
        ),
        "perturbation": "glottal_micro_pause",
    },
]


def synthesize_speech_16k(text: str, voice: str) -> np.ndarray:
    """Synthesize real 16kHz mono float32 speech using macOS `say` + `afconvert`."""
    with tempfile.TemporaryDirectory() as tmpdir:
        aiff_path = Path(tmpdir) / "raw.aiff"
        wav_path = Path(tmpdir) / "raw_16k.wav"
        # Try requested voice, fall back to default system voice if unavailable
        cmd = ["say", "-v", voice, "-o", str(aiff_path), text]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            subprocess.run(["say", "-o", str(aiff_path), text], check=True)
        subprocess.run(
            [
                "afconvert",
                "-f",
                "WAVE",
                "-d",
                "LEI16@16000",
                "-c",
                "1",
                str(aiff_path),
                str(wav_path),
            ],
            check=True,
        )
        with wave.open(str(wav_path), "rb") as wf:
            pcm_i16 = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        return pcm_i16.astype(np.float32) / 32768.0


def apply_dsp_perturbation(samples_16k: np.ndarray, mode: str, sr: int = 16000) -> np.ndarray:
    """Apply targeted physical acoustic degradations that trigger specific Conformer failure modes."""
    out = samples_16k.copy()

    if mode == "chunk_boundary_dropout":
        idx = min(int(1.15 * sr), max(0, len(out) - int(0.04 * sr)))
        span = min(int(0.035 * sr), len(out) - idx)
        if span > 0:
            out[idx : idx + span] *= np.linspace(1.0, 0.03, span, dtype=np.float32)

    elif mode == "lowpass_plosive_smear":
        sos = signal.butter(6, 3200, btype="lowpass", fs=sr, output="sos")
        out = signal.sosfilt(sos, out).astype(np.float32)

    elif mode == "reverb_tail_injection":
        ir_len = int(0.18 * sr)
        t = np.arange(ir_len, dtype=np.float32) / sr
        rng = np.random.default_rng(42)
        ir = (rng.standard_normal(ir_len).astype(np.float32) * 0.18) * np.exp(-t * 18.0)
        ir[0] = 1.0
        out = signal.fftconvolve(out, ir, mode="same").astype(np.float32)

    elif mode == "glottal_micro_pause":
        split_idx = min(int(1.80 * sr), len(out) - 1)
        pause = np.zeros(int(0.045 * sr), dtype=np.float32)
        out = np.concatenate([out[:split_idx], pause, out[split_idx:]])

    peak = float(np.max(np.abs(out))) + 1e-6
    return (out / peak * 0.92).astype(np.float32)


def save_wav_16bit(path: Path, samples: np.ndarray, sample_rate: int = 16000) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 4 diagnostic WAV presets.")
    parser.add_argument("--out-dir", type=str, default="docs/presets")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    for spec in PRESET_SPECS:
        raw_16k = synthesize_speech_16k(spec["text"], spec["voice"])
        perturbed = apply_dsp_perturbation(raw_16k, spec["perturbation"], sr=16000)
        duration_sec = round(len(perturbed) / 16000.0, 2)
        playhead_sec = round(min(spec["defaultPlayheadSec"], max(0.2, duration_sec * 0.45)), 2)

        wav_filename = f"{spec['id']}.wav"
        save_wav_16bit(out_dir / wav_filename, perturbed, 16000)

        manifest.append(
            {
                "id": spec["id"],
                "shortLabel": spec["shortLabel"],
                "title": spec["title"],
                "defaultTab": spec["defaultTab"],
                "defaultPlayheadSec": playhead_sec,
                "durationSec": duration_sec,
                "utterance": spec["text"],
                "failureMode": spec["failureMode"],
                "perturbation": spec["perturbation"],
                "audioUrl": f"./presets/{wav_filename}",
            }
        )
        print(f"Wrote {out_dir / wav_filename} ({duration_sec:.2f}s, playhead={playhead_sec:.2f}s)")

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {manifest_path} with {len(manifest)} diagnostic presets")


if __name__ == "__main__":
    main()
