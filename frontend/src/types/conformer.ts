export type InspectorTabId =
  | 'end-to-end'
  | 'stage1-subsampling'
  | 'block-attention-conv'
  | 'output-ctc-lattice';

export type PlaybackRate = 0.5 | 1 | 2;
export type ZoomLevel = 1 | 1.1 | 2;
export type SourceMode = 'empty' | 'wav' | 'microphone' | 'model-payload';

export interface ResidualNorms {
  ffn1: number;
  mhsa: number;
  conv1d: number;
  ffn2: number;
}

export interface MacaronBlockTelemetry {
  blockIndex: number; // 0..N-1 (Block 01 .. Block N)
  numHeads: number;
  /** Flattened [num_heads, T_enc, T_enc] attention probability matrix */
  mhsaWeights: Float32Array;
  /** [T_enc] depthwise Conv1D (K=31, GLU) activation norms */
  conv1dActivations: Float32Array;
  /** Signed bipolar Conv1D GLU channel activations [T_enc] */
  conv1dSignedActivations: Float32Array;
  /** Mean residual stream L2 norms for Macaron sub-layers */
  residualNorms: ResidualNorms;
  /** Optional per-frame [T_enc * 4] Macaron L2 norms (ffn1, mhsa, conv1d, ffn2) */
  frameResidualNorms?: Float32Array;
}

export interface DiagnosticPreset {
  id: string;
  shortLabel: string;
  title: string;
  verdict?: 'PASS' | 'FAIL';
  expectedHead?: string;
  defaultTab: InspectorTabId;
  defaultPlayheadSec: number;
  durationSec: number;
  utterance: string;
  failureMode: string;
  perturbation: string;
  audioUrl: string;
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
  ctcBlankBaseline?: Float32Array | number[];
  ctcPeakEmissions?: Float32Array | number[];
  vocabSize?: number;
  bpeLattice?: BpeTokenSpan[];
  beamHypotheses?: CtcBeamHypothesis[];
  intentScores?: Record<string, number>;
}

export interface IntentTimelinePoint {
  timeSec: number;
  topHead: string;
  topScore: number;
  runnerUpHead: string;
  runnerUpScore: number;
  isInteresting: number;
  matchedHeads: string[];
}

export interface WordLatticeNode {
  id: string;
  word: string;
  startSec: number;
  endSec: number;
  confidence: number;
  alternatives: Array<{ word: string; confidence: number }>;
  source: 'web-speech' | 'whisper-onnx';
}

export interface ConformerTelemetryData {
  /** Raw 16kHz PCM audio samples (empty until recorded or uploaded) */
  pcmSamples: Float32Array;
  sampleRate: number;
  /** Actual timeline duration in seconds (0 when empty) */
  displayDurationSec: number;
  /** Actual acoustic buffer duration in seconds (0 when empty) */
  bufferDurationSec: number;
  /** Flattened [T_mel, 80] 80-bin Log-Mel Spectrogram (normalized 0..1) */
  melSpectrogram: Float32Array;
  melFrames: number;
  melBins: number;
  /** Per-frame real RMS level in dBFS for each mel frame */
  frameRmsDb: Float32Array;
  /** Real 4x time-strided (40ms) mean mel energy per encoder-stride window */
  strideFrameEnergy: Float32Array;
  /** Flattened [T_enc, d_model] subsampled frames (only populated from PyTorch telemetry JSON) */
  subsampledFrames: Float32Array;
  encoderFrames: number;
  dModel: number;
  /** Per-block telemetry (populated from live inherent.onnx or PyTorch telemetry JSON) */
  macaronBlocks: MacaronBlockTelemetry[];
  /** Flattened [T_enc, vocab_size] CTC probabilities (only populated from PyTorch telemetry JSON) */
  ctcSpikes: Float32Array;
  vocabSize: number;
  /** [T_enc] probability of <blk> blank token (only populated from PyTorch telemetry JSON) */
  ctcBlankBaseline: Float32Array;
  /** [T_enc] peak non-blank emission probability per frame (only populated from PyTorch telemetry JSON) */
  ctcPeakEmissions: Float32Array;
  /** Time-aligned subword tokens (only populated from PyTorch telemetry JSON) */
  bpeLattice: BpeTokenSpan[];
  /** Ranked beam hypotheses (only populated from PyTorch telemetry JSON) */
  beamHypotheses: CtcBeamHypothesis[];
  /** Live timestamped ONNX 13-head intent branching history */
  intentTimeline: IntentTimelinePoint[];
  /** Real spoken word lattice from Web Speech API (mic) or Whisper ONNX (WAV/preset) */
  wordLattice: WordLatticeNode[];
  /** Measured ONNX or model latency in ms (null if not yet run) */
  encoderLatencyMs: number | null;
  sourceMode: SourceMode;
  sourceLabel: string;
  /** Real 13-head ONNX intent scores aligned with src/inherent/__init__.py HEAD_ORDER */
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
  tooltip: string;
  theme: 'light' | 'dark';
  accentColor: string;
}

export const INSPECTOR_TABS: TabDefinition[] = [
  {
    id: 'end-to-end',
    shortLabel: 'Overview',
    titlePrefix: 'Overview',
    getTitle: () => 'Inherent — Audio Flow Overview',
    tooltip: 'Inspect your recorded or uploaded PCM waveform, 80-bin Log-Mel spectrogram, and live 13-head ONNX intent scores.',
    theme: 'light',
    accentColor: '#10B981',
  },
  {
    id: 'stage1-subsampling',
    shortLabel: 'Spectrogram',
    titlePrefix: 'Spectrogram',
    getTitle: () => 'Inherent — 80-Bin Log-Mel & 4× Frame Grouping',
    tooltip: 'Zoom into the 80-bin Log-Mel spectrogram (10ms stride), 4× frame windows (40ms), and exact per-bin energy at the playhead.',
    theme: 'light',
    accentColor: '#EF4444',
  },
  {
    id: 'block-attention-conv',
    shortLabel: 'Encoder',
    titlePrefix: 'Encoder',
    getTitle: (blockIndex: number) =>
      `Inherent — Conformer Block ${String(blockIndex + 1).padStart(2, '0')} (MHSA & Conv1D)`,
    tooltip: 'Inspect per-block MHSA attention weights, Depthwise Conv1D activations, and Macaron residual norms from live ONNX inference.',
    theme: 'light',
    accentColor: '#F97316',
  },
  {
    id: 'output-ctc-lattice',
    shortLabel: 'Intents',
    titlePrefix: 'Intents',
    getTitle: () => 'Inherent — 13-Head ONNX Intent Routing',
    tooltip: 'View live 13-head ONNX intent probabilities vs thresholds, plus CTC/BPE token alignment when loaded from a telemetry JSON.',
    theme: 'light',
    accentColor: '#EA580C',
  },
];
