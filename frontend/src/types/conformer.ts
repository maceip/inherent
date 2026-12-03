export type InspectorTabId =
  | 'end-to-end'
  | 'stage1-subsampling'
  | 'block-attention-conv'
  | 'output-ctc-lattice';

export type PlaybackRate = 0.5 | 1 | 2;
export type ZoomLevel = 1 | 1.1 | 2;
export type SourceMode = 'deterministic' | 'wav' | 'microphone' | 'model-payload';

export interface ResidualNorms {
  ffn1: number;
  mhsa: number;
  conv1d: number;
  ffn2: number;
}

export interface MacaronBlockTelemetry {
  blockIndex: number; // 0..15 (Block 01 .. Block 16)
  numHeads: number;
  /** Flattened [num_heads, T_enc, T_enc] attention probability matrix */
  mhsaWeights: Float32Array;
  /** [T_enc] depthwise Conv1D (K=31, GLU) activation norms */
  conv1dActivations: Float32Array;
  /** Signed bipolar Conv1D GLU channel activations [T_enc] for symmetric oscilloscope rendering */
  conv1dSignedActivations: Float32Array;
  /** Residual stream L2 norms for Macaron sub-layers */
  residualNorms: ResidualNorms;
}

export interface BpeTokenSpan {
  id: string;
  token: string;
  startFrame: number;
  endFrame: number;
  peakFrame: number;
  confidence: number;
  beamPath: number;
  tier: 'primary' | 'secondary';
  alternatives?: string[];
  originalParts?: BpeTokenSpan[];
}

export interface LatticeBranch {
  id: string;
  fromFrame: number;
  toFrame: number;
  token: string;
  probability: number;
  isTopBeam: boolean;
  lane: 'upper' | 'lower';
}

export interface CtcBeamHypothesis {
  id: string;
  score: number;
  tokens: string[];
  label: string;
  transitionType: 'emit' | 'merge' | 'blank-skip';
  frameStart: number;
  frameEnd: number;
  active: boolean;
}

export interface ConformerModelPayload {
  sampleRate?: number;
  durationSec?: number;
  pcmSamples?: Float32Array | number[];
  melSpectrogram?: Float32Array | number[];
  melFrames?: number;
  melBins?: number;
  subsampledFrames?: Float32Array | number[];
  encoderFrames?: number;
  dModel?: number;
  encoderLatencyMs?: number;
  macaronBlocks?: Array<{
    blockIndex: number;
    numHeads?: number;
    mhsaWeights: Float32Array | number[] | number[][][];
    conv1dActivations: Float32Array | number[];
    residualNorms: ResidualNorms;
  }>;
  ctcSpikes?: Float32Array | number[];
  vocabSize?: number;
  bpeLattice?: BpeTokenSpan[];
  intentScores?: Record<string, number>;
}

export interface ConformerTelemetryData {
  /** Raw 16kHz/24kHz PCM audio samples */
  pcmSamples: Float32Array;
  sampleRate: number;
  /** Display timeline duration (300s / 05:00.00 studio ruler or actual WAV duration) */
  displayDurationSec: number;
  /** Actual acoustic buffer duration in seconds (5.0s = 500 mel frames = 125 enc frames at 40ms) */
  bufferDurationSec: number;
  /** Flattened [T_mel, 80] 80-bin Log-Mel Spectrogram */
  melSpectrogram: Float32Array;
  melFrames: number;
  melBins: number;
  /** Flattened [T_enc, d_model] 4x Conv2D subsampled frames ([1, 125, 512]) */
  subsampledFrames: Float32Array;
  encoderFrames: number;
  dModel: number;
  /** Per-block telemetry for Block 01..Block 16 (indices 0..15) */
  macaronBlocks: MacaronBlockTelemetry[];
  /** Flattened [T_enc, vocab_size] log-softmax CTC emission probabilities */
  ctcSpikes: Float32Array;
  vocabSize: number;
  /** [T_enc] probability of <blk> blank token */
  ctcBlankBaseline: Float32Array;
  /** [T_enc] peak non-blank emission probability per frame */
  ctcPeakEmissions: Float32Array;
  /** Time-aligned subword tokens with frame spans, beam paths, and confidence scores */
  bpeLattice: BpeTokenSpan[];
  /** Lower/upper competing beam transitions for Tab 4 lattice DAG */
  latticeBranches: LatticeBranch[];
  /** Ranked beam hypotheses for Tab 4 right-hand sidebar */
  beamHypotheses: CtcBeamHypothesis[];
  /** Inference telemetry metadata */
  encoderLatencyMs: number;
  sourceMode: SourceMode;
  sourceLabel: string;
  /** Inherent 13-head intent scores aligned with src/inherent/__init__.py HEAD_ORDER */
  intentScores: Record<string, number>;
}

export const INHERENT_HEAD_ORDER = [
  'isInteresting',
  'hasAddToListIntent',
  'hasTermSearchQuery',
  'hasPhotoQuery',
  'hasCalendarEvent',
  'hasCreateDocIntent',
  'hasPersonContext',
  'hasEventContext',
  'hasDeepResearchIntent',
  'hasInsightIntent',
  'hasBrowsingAgentIntent',
  'hasCallingAgentIntent',
  'hasStartTimerIntent',
] as const;

export interface TabDefinition {
  id: InspectorTabId;
  shortLabel: string;
  titlePrefix: string;
  getTitle: (blockIndex: number) => string;
  theme: 'light' | 'dark';
  accentColor: string;
}

export const INSPECTOR_TABS: TabDefinition[] = [
  {
    id: 'end-to-end',
    shortLabel: 'Flow',
    titlePrefix: 'End-to-End',
    getTitle: () => 'Conformer End-to-End Audio Flow Inspector',
    theme: 'light',
    accentColor: '#10B981',
  },
  {
    id: 'stage1-subsampling',
    shortLabel: 'Stage 1',
    titlePrefix: 'Stage 1',
    getTitle: () => 'Conformer Stage 1: 80-Bin Log-Mel Spectrogram & 4x Conv2D Subsampling',
    theme: 'light',
    accentColor: '#EF4444',
  },
  {
    id: 'block-attention-conv',
    shortLabel: 'Block MHSA',
    titlePrefix: 'Macaron Block',
    getTitle: (blockIndex: number) =>
      `Conformer Block ${String(blockIndex + 1).padStart(2, '0')}: Multi-Head Self-Attention & Depthwise Conv1D`,
    theme: 'dark',
    accentColor: '#F97316',
  },
  {
    id: 'output-ctc-lattice',
    shortLabel: 'CTC Lattice',
    titlePrefix: 'Output',
    getTitle: () => 'Conformer Output: Log-Softmax CTC Spikes & BPE Subword Lattice',
    theme: 'light',
    accentColor: '#EA580C',
  },
];
