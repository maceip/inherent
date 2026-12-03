import torch

from inherent.config import ModelConfig
from inherent.models import ConformerTelemetryExtractor, JointAudioIntentModel, SmallConformer


def test_telemetry_extractor_captures_small_conformer_layers():
    cfg = ModelConfig(hidden_size=64, num_layers=4, num_attention_heads=4, conv_kernel_size=15)
    model = SmallConformer(cfg)
    extractor = ConformerTelemetryExtractor(model)

    mel = torch.randn(1, 32, cfg.mel_bins)
    payload = extractor.inspect(mel)

    assert payload["melFrames"] == 32
    assert payload["melBins"] == cfg.mel_bins
    assert payload["encoderFrames"] == 8  # 4x temporal subsampling
    assert payload["dModel"] == 64
    assert len(payload["subsampledFrames"]) == 8 * 64
    assert len(payload["macaronBlocks"]) == 4

    block0 = payload["macaronBlocks"][0]
    assert block0["blockIndex"] == 0
    assert len(block0["mhsaWeights"]) == 4  # 4 attention heads
    assert len(block0["mhsaWeights"][0]) == 8
    assert len(block0["mhsaWeights"][0][0]) == 8
    assert len(block0["conv1dActivations"]) == 8
    assert set(block0["residualNorms"].keys()) == {"ffn1", "mhsa", "conv1d", "ffn2"}


def test_telemetry_extractor_captures_intent_scores_for_joint_model():
    cfg = ModelConfig(hidden_size=64, num_layers=2, num_attention_heads=4, conv_kernel_size=15)
    model = JointAudioIntentModel(cfg)
    extractor = ConformerTelemetryExtractor(model)

    mel = torch.randn(1, 20, cfg.mel_bins)
    payload = extractor.inspect(mel)

    assert payload["encoderFrames"] == 5
    assert len(payload["macaronBlocks"]) == 2
    assert len(payload["intentScores"]) == cfg.num_heads
    assert all(0.0 <= score <= 1.0 for score in payload["intentScores"].values())
