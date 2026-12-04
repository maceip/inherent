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


class ObservableConformerWrapper(torch.nn.Module):
    """ONNX-exportable wrapper around JointAudioIntentModel exposing real layer tensors.

    Returns 5 real tensors from a single forward pass:
      1. intent_output:            [B, 13] sigmoid-ready logits
      2. subsampled_frames:        [B, T_enc, D] 4x TemporalConvSubsampler output
      3. block_mhsa_weights:       [num_blocks, B, H, T_enc, T_enc] Softmax attention
      4. block_conv1d_activations: [num_blocks, B, T_enc] Depthwise Conv1D GLU L2 norms
      5. block_macaron_norms:      [num_blocks, B, T_enc, 4] FFN1/MHSA/Conv1D/FFN2 L2 norms
    """

    def __init__(self, model: JointAudioIntentModel):
        super().__init__()
        self.model = model

    def forward(
        self, mel_spectrogram: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        conformer = self.model.backbone
        x, _ = conformer.subsample(mel_spectrogram, lengths=None)
        subsampled_out = x
        x = conformer.positional_encoding(x)

        mhsa_list: list[torch.Tensor] = []
        conv_list: list[torch.Tensor] = []
        norm_list: list[torch.Tensor] = []

        for block in conformer.layers:
            assert isinstance(block, ConformerBlock)
            ffn1_out = 0.5 * block.ffn1(x)
            x = x + ffn1_out

            attn_in = block.attn_norm(x)
            attn_mod = block.attn
            batch, time_steps, hidden = attn_in.shape
            qkv = attn_mod.qkv(attn_in)
            q = (
                qkv[..., :hidden]
                .view(batch, time_steps, attn_mod.n_heads, attn_mod.head_dim)
                .permute(0, 2, 1, 3)
            )
            k = (
                qkv[..., hidden : 2 * hidden]
                .view(batch, time_steps, attn_mod.n_heads, attn_mod.head_dim)
                .permute(0, 2, 1, 3)
            )
            v = (
                qkv[..., 2 * hidden :]
                .view(batch, time_steps, attn_mod.n_heads, attn_mod.head_dim)
                .permute(0, 2, 1, 3)
            )
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(attn_mod.head_dim)
            weights = torch.softmax(scores, dim=-1)
            context = (
                torch.matmul(weights, v)
                .transpose(1, 2)
                .contiguous()
                .view(batch, time_steps, hidden)
            )
            mhsa_out = attn_mod.out(context)
            x = x + mhsa_out

            conv_out = block.conv(x, padding_mask=None)
            x = x + conv_out

            ffn2_out = 0.5 * block.ffn2(x)
            x = block.norm(x + ffn2_out)

            ffn1_norm = torch.sqrt(torch.sum(ffn1_out * ffn1_out, dim=-1) + 1e-8)
            mhsa_norm = torch.sqrt(torch.sum(mhsa_out * mhsa_out, dim=-1) + 1e-8)
            conv_norm = torch.sqrt(torch.sum(conv_out * conv_out, dim=-1) + 1e-8)
            ffn2_norm = torch.sqrt(torch.sum(ffn2_out * ffn2_out, dim=-1) + 1e-8)

            mhsa_list.append(weights)
            conv_list.append(conv_norm)
            norm_list.append(torch.stack([ffn1_norm, mhsa_norm, conv_norm, ffn2_norm], dim=-1))

        encoded = conformer.norm(x)
        pooled = self.model.attn_pool(encoded, padding_mask=None)
        intent_output = torch.cat(
            [self.model.interesting_head(pooled), self.model.intent_head(pooled)], dim=-1
        )

        all_mhsa = torch.stack(mhsa_list, dim=0)
        all_conv = torch.stack(conv_list, dim=0)
        all_norms = torch.stack(norm_list, dim=0)
        return intent_output, subsampled_out, all_mhsa, all_conv, all_norms
