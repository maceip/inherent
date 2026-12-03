"""Non-invasive PyTorch forward-pass telemetry hooks for SmallConformer.

Captures intermediate representations (4x temporal subsampling frames, per-block
MHSA attention matrices, K=31 depthwise Conv1D GLU activation norms, Macaron
residual norms, and intent head probabilities) without altering the runtime
forward() contract of SmallConformer or JointAudioIntentModel.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import torch

from .. import HEAD_ORDER
from .architecture import ConformerBlock, JointAudioIntentModel, SmallConformer


@dataclass
class BlockTelemetrySnapshot:
    """Intermediate telemetry captured from a single Macaron ConformerBlock."""

    block_index: int
    mhsa_weights: list[list[list[float]]]
    conv1d_activations: list[float]
    residual_norms: dict[str, float]


class ConformerTelemetryExtractor:
    """Attach forward hooks to SmallConformer / JointAudioIntentModel to capture layer telemetry."""

    def __init__(self, model: SmallConformer | JointAudioIntentModel):
        self.model = model
        self.conformer: SmallConformer = (
            model.backbone if isinstance(model, JointAudioIntentModel) else model
        )

    @torch.no_grad()
    def inspect(
        self,
        mel: torch.Tensor,
        lengths: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Run one forward pass and return a JSON-serializable telemetry payload."""
        handles: list[torch.utils.hooks.RemovableHandle] = []
        subsampled_holder: dict[str, torch.Tensor] = {}
        block_cache: dict[int, dict[str, Any]] = {
            idx: {"residual_norms": {}} for idx in range(len(self.conformer.layers))
        }

        def _subsample_hook(_module: torch.nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
            tensor = output[0] if isinstance(output, tuple) else output
            subsampled_holder["frames"] = tensor[0].detach().cpu()

        handles.append(self.conformer.subsample.register_forward_hook(_subsample_hook))

        for block_idx, block in enumerate(self.conformer.layers):
            assert isinstance(block, ConformerBlock)
            self._register_block_hooks(block_idx, block, block_cache, handles)

        t0 = time.perf_counter()
        try:
            was_training = self.model.training
            self.model.eval()
            raw_out = self.model(mel, lengths=lengths, padding_mask=padding_mask)
            if was_training:
                self.model.train()
        finally:
            for handle in handles:
                handle.remove()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        intent_scores: dict[str, float] = {}
        if isinstance(self.model, JointAudioIntentModel) and isinstance(raw_out, torch.Tensor):
            probs = torch.sigmoid(raw_out[0]).detach().cpu().tolist()
            intent_scores = {
                head: float(score) for head, score in zip(HEAD_ORDER, probs, strict=True)
            }

        subsampled = subsampled_holder.get("frames")
        t_enc = int(subsampled.shape[0]) if subsampled is not None else 0
        d_model = int(subsampled.shape[1]) if subsampled is not None else 0

        macaron_blocks: list[dict[str, Any]] = []
        for idx in range(len(self.conformer.layers)):
            entry = block_cache[idx]
            norms = entry["residual_norms"]
            macaron_blocks.append(
                {
                    "blockIndex": idx,
                    "mhsaWeights": entry.get("mhsa_weights", []),
                    "conv1dActivations": entry.get("conv1d_activations", []),
                    "residualNorms": {
                        "ffn1": float(norms.get("ffn1", 0.0)),
                        "mhsa": float(norms.get("mhsa", 0.0)),
                        "conv1d": float(norms.get("conv1d", 0.0)),
                        "ffn2": float(norms.get("ffn2", 0.0)),
                    },
                }
            )

        return {
            "melFrames": int(mel.shape[1]),
            "melBins": int(mel.shape[2]),
            "encoderFrames": t_enc,
            "dModel": d_model,
            "encoderLatencyMs": round(elapsed_ms, 2),
            "subsampledFrames": subsampled.flatten().tolist() if subsampled is not None else [],
            "macaronBlocks": macaron_blocks,
            "intentScores": intent_scores,
        }

    def _register_block_hooks(
        self,
        block_idx: int,
        block: ConformerBlock,
        cache: dict[int, dict[str, Any]],
        handles: list[torch.utils.hooks.RemovableHandle],
    ) -> None:
        def _ffn1_hook(_m: torch.nn.Module, _inp: tuple[Any, ...], out: torch.Tensor) -> None:
            cache[block_idx]["residual_norms"]["ffn1"] = float((0.5 * out[0]).norm(dim=-1).mean().item())

        def _ffn2_hook(_m: torch.nn.Module, _inp: tuple[Any, ...], out: torch.Tensor) -> None:
            cache[block_idx]["residual_norms"]["ffn2"] = float((0.5 * out[0]).norm(dim=-1).mean().item())

        def _attn_hook(module: torch.nn.Module, inp: tuple[Any, ...], out: torch.Tensor) -> None:
            x = inp[0]
            batch, time_steps, _hidden = x.shape
            qkv = module.qkv(x)
            n_heads = module.n_heads
            head_dim = module.head_dim
            hidden = module.hidden
            q = qkv[..., :hidden].view(batch, time_steps, n_heads, head_dim).permute(0, 2, 1, 3)
            k = (
                qkv[..., hidden : 2 * hidden]
                .view(batch, time_steps, n_heads, head_dim)
                .permute(0, 2, 1, 3)
            )
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
            weights = torch.softmax(scores, dim=-1)[0].detach().cpu()
            cache[block_idx]["mhsa_weights"] = weights.tolist()
            cache[block_idx]["residual_norms"]["mhsa"] = float(out[0].norm(dim=-1).mean().item())

        def _conv_hook(_m: torch.nn.Module, _inp: tuple[Any, ...], out: torch.Tensor) -> None:
            norms = out[0].detach().cpu().norm(dim=-1)
            cache[block_idx]["conv1d_activations"] = norms.tolist()
            cache[block_idx]["residual_norms"]["conv1d"] = float(norms.mean().item())

        handles.append(block.ffn1.register_forward_hook(_ffn1_hook))
        handles.append(block.attn.register_forward_hook(_attn_hook))
        handles.append(block.conv.register_forward_hook(_conv_hook))
        handles.append(block.ffn2.register_forward_hook(_ffn2_hook))
