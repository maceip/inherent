#!/usr/bin/env python3
"""Export the real EC2-trained production SmallConformer checkpoint (`best.pt`)
wrapped in `ObservableConformerWrapper` to `docs/assets/inherent.onnx` with
dynamic INT8 weight quantization so it loads fast in onnxruntime-web while
exposing all 5 real tensors:
  - intent_output               [1, 13]
  - subsampled_frames           [1, T_enc, 256]
  - block_mhsa_weights          [6, 1, 4, T_enc, T_enc]
  - block_conv1d_activations    [6, 1, T_enc]
  - block_macaron_norms         [6, 1, T_enc, 4]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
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
    "has_add_to_list_intent": 0.65,
    "has_term_search_query": 0.68,
    "has_photo_query": 0.68,
    "has_calendar_event": 0.65,
    "has_create_doc_intent": 0.68,
    "has_person_context": 0.56,
    "has_event_context": 0.60,
    "has_deep_research_intent": 0.68,
    "has_insight_intent": 0.68,
    "has_browsing_agent_intent": 0.68,
    "has_calling_agent_intent": 0.68,
    "has_start_timer_intent": 0.65,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export real EC2 production checkpoint to observable ONNX.")
    parser.add_argument("--checkpoint", type=str, default="artifacts/model-groups/ec2-production/best.pt")
    parser.add_argument("--out", type=str, default="docs/assets/inherent.onnx")
    parser.add_argument("--meta", type=str, default="docs/assets/inherent.onnx.metadata.json")
    args = parser.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ck["config"]["model"])
    model = JointAudioIntentModel(cfg).eval()
    model.load_state_dict(ck["model_state_dict"])
    wrapper = ObservableConformerWrapper(model).eval()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dummy_mel = torch.randn(1, 160, cfg.mel_bins, dtype=torch.float32)

    with tempfile.TemporaryDirectory() as tmpdir:
        fp32_path = Path(tmpdir) / "ec2_observable_fp32.onnx"
        torch.onnx.export(
            wrapper,
            (dummy_mel,),
            str(fp32_path),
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
        print(f"FP32 ONNX size: {fp32_path.stat().st_size / (1024 * 1024):.2f} MB")

        # Quantize Linear/MatMul weights to QUInt8 so the browser bundle is ~9 MB (same as TFLite)
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(out_path),
            weight_type=QuantType.QUInt8,
        )

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Quantized observable ONNX: {out_path} ({size_mb:.2f} MB)")

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    test_mel = np.random.randn(1, 200, cfg.mel_bins).astype(np.float32)
    outputs = sess.run(None, {"mel_spectrogram": test_mel})
    names = [o.name for o in sess.get_outputs()]
    for name, arr in zip(names, outputs):
        print(f"  {name:28s}: {tuple(arr.shape)} ({arr.dtype})")

    meta = {
        "version": "1.0.0-ec2-observable",
        "backend": "onnx",
        "artifact_format": "onnx",
        "training_hash": f"ec2-production-step-{ck.get('step', 100000)}",
        "input_tensor": "mel_spectrogram",
        "output_tensor": "intent_output",
        "observable_outputs": names,
        "head_order": list(HEAD_ORDER),
        "threshold_keys_in_order": THRESHOLD_KEYS,
        "default_thresholds": DEFAULT_THRESHOLDS,
        "artifact_size_bytes": out_path.stat().st_size,
        "reports": {},
        "notes": (
            "Real EC2 production SmallConformer (step 100k, hidden=256, 6 layers, 4 heads, K=31) "
            "exported via ObservableConformerWrapper with dynamic QUInt8 weights for browser WebGPU/WASM."
        ),
        "config": {
            "model": {
                "backbone": cfg.backbone,
                "num_heads": cfg.num_heads,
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
                "quantization": "dynamic_quint8",
                "browser_padding_value": -12.0,
                "browser_inference_window_seconds": 6.0,
            },
        },
    }
    Path(args.meta).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote metadata to {args.meta}")


if __name__ == "__main__":
    main()
