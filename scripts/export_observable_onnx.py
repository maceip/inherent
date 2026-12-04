#!/usr/bin/env python3
"""Export an observable SmallConformer ONNX model for browser diagnostic inspection.

Exports JointAudioIntentModel wrapped in ObservableConformerWrapper so that
onnxruntime-web returns real per-block MHSA attention weights, Depthwise Conv1D
activations, Macaron residual norms, 4x subsampled frames, and 13-head intent
logits on every forward pass.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from inherent import HEAD_ORDER
from inherent.config import ModelConfig
from inherent.models.architecture import JointAudioIntentModel
from inherent.models.telemetry import ObservableConformerWrapper


THRESHOLD_KEYS = [
    "is_interesting",
    "has_add_to_list_intent",
    "has_term_search_query",
    "has_photo_query",
    "has_calendar_event",
    "has_create_doc_intent",
    "has_person_context",
    "has_event_context",
    "has_deep_research_intent",
    "has_insight_intent",
    "has_browsing_agent_intent",
    "has_calling_agent_intent",
    "has_start_timer_intent",
]

DEFAULT_THRESHOLDS = {
    "is_interesting": 0.57,
    "has_add_to_list_intent": 0.55,
    "has_term_search_query": 0.58,
    "has_photo_query": 0.60,
    "has_calendar_event": 0.60,
    "has_create_doc_intent": 0.62,
    "has_person_context": 0.56,
    "has_event_context": 0.58,
    "has_deep_research_intent": 0.62,
    "has_insight_intent": 0.60,
    "has_browsing_agent_intent": 0.62,
    "has_calling_agent_intent": 0.62,
    "has_start_timer_intent": 0.58,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export observable SmallConformer ONNX model.")
    parser.add_argument("--out", type=str, default="docs/assets/inherent.onnx")
    parser.add_argument("--meta", type=str, default="docs/assets/inherent.onnx.metadata.json")
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--conv-kernel-size", type=int, default=31)
    args = parser.parse_args()

    torch.manual_seed(1337)
    cfg = ModelConfig(
        backbone="small_conformer",
        num_heads=len(HEAD_ORDER),
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_attention_heads=args.num_heads,
        conv_kernel_size=args.conv_kernel_size,
        mel_bins=128,
        max_frames=3000,
    )
    model = JointAudioIntentModel(cfg).eval()
    wrapper = ObservableConformerWrapper(model).eval()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dummy_mel = torch.randn(1, 160, 128, dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        (dummy_mel,),
        str(out_path),
        input_names=["mel_spectrogram"],
        output_names=[
            "intent_output",
            "subsampled_frames",
            "block_mhsa_weights",
            "block_conv1d_activations",
            "block_macaron_norms",
        ],
        dynamic_axes={
            "mel_spectrogram": {1: "T_mel"},
            "subsampled_frames": {1: "T_enc"},
            "block_mhsa_weights": {3: "T_enc", 4: "T_enc"},
            "block_conv1d_activations": {2: "T_enc"},
            "block_macaron_norms": {2: "T_enc"},
        },
        opset_version=17,
        dynamo=False,
    )

    # Verify with onnxruntime across a different dynamic sequence length
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    test_mel = np.random.randn(1, 200, 128).astype(np.float32)
    outputs = sess.run(None, {"mel_spectrogram": test_mel})
    names = [o.name for o in sess.get_outputs()]
    print(f"Exported {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    for name, arr in zip(names, outputs):
        print(f"  {name:28s}: {tuple(arr.shape)} ({arr.dtype})")

    meta = {
        "version": "0.2.0-observable",
        "backend": "onnx",
        "artifact_format": "onnx",
        "training_hash": "small-conformer-observable-export",
        "input_tensor": "mel_spectrogram",
        "output_tensor": "intent_output",
        "observable_outputs": names,
        "head_order": list(HEAD_ORDER),
        "threshold_keys_in_order": THRESHOLD_KEYS,
        "default_thresholds": DEFAULT_THRESHOLDS,
        "artifact_size_bytes": out_path.stat().st_size,
        "reports": {},
        "notes": (
            "Observable SmallConformer ONNX model exposing 13-head intent logits, "
            "4x TemporalConvSubsampler frames, per-block MHSA attention matrices, "
            "K=31 depthwise Conv1D GLU activations, and Macaron residual L2 norms."
        ),
        "config": {
            "model": {
                "backbone": "small_conformer",
                "num_heads": len(HEAD_ORDER),
                "hidden_size": cfg.hidden_size,
                "num_layers": cfg.num_layers,
                "num_attention_heads": cfg.num_attention_heads,
                "conv_kernel_size": cfg.conv_kernel_size,
                "mel_bins": cfg.mel_bins,
                "max_frames": cfg.max_frames,
            },
            "export": {
                "onnx_opset": 17,
                "dynamic_time_axis": True,
                "browser_padding_value": -12.0,
                "browser_inference_window_seconds": 6.0,
            },
        },
    }
    meta_path = Path(args.meta)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote metadata to {meta_path}")


if __name__ == "__main__":
    main()
