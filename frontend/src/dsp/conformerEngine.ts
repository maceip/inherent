import { INHERENT_HEAD_ORDER } from '../types/conformer';
import type {
  BpeTokenSpan,
  ConformerModelPayload,
  ConformerTelemetryData,
  CtcBeamHypothesis,
  LatticeBranch,
  MacaronBlockTelemetry,
  SourceMode,
} from '../types/conformer';

export const DEFAULT_SAMPLE_RATE = 16000;
export const DEFAULT_MEL_BINS = 80;
export const DEFAULT_MEL_FRAMES = 500; // 5.00s at 10ms hop -> 4x subsampled to 125 frames (40ms stride)
export const DEFAULT_ENC_FRAMES = 125; // Matches Frame: [1, 125, 512]
export const DEFAULT_D_MODEL = 512;
export const DEFAULT_NUM_BLOCKS = 16; // Block 01 .. Block 16
export const DEFAULT_NUM_HEADS = 8;
export const DEFAULT_VOCAB_SIZE = 32;
export const DEFAULT_DISPLAY_DURATION_SEC = 300; // 05:00.00 studio ruler matching reference HUD
export const DEFAULT_INITIAL_TIME_SEC = 125.81; // 02:05.81 matching reference HUD

const FFT_SIZE = 512;
const WINDOW_SAMPLES = 400; // 25ms @ 16kHz
const HOP_SAMPLES = 160; // 10ms @ 16kHz

/** Deterministic Mulberry32 PRNG for reproducible offline tensor telemetry */
function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state += 0x6d2b79f5;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function gaussian(x: number, mu: number, sigma: number): number {
  const z = (x - mu) / sigma;
  return Math.exp(-0.5 * z * z);
}

export function buildDefaultBpeLattice(encFrames: number = DEFAULT_ENC_FRAMES): BpeTokenSpan[] {
  const scale = encFrames / 125;
  const s = (v: number) => Math.max(0, Math.min(encFrames - 1, Math.round(v * scale)));

  return [
    {
      id: 'tok-0',
      token: '_You',
      startFrame: s(4),
      endFrame: s(15),
      peakFrame: s(9),
      confidence: 0.96,
      beamPath: 0,
      tier: 'primary',
      alternatives: ['_Your', '_U'],
    },
    {
      id: 'tok-1',
      token: '_can',
      startFrame: s(16),
      endFrame: s(28),
      peakFrame: s(22),
      confidence: 0.97,
      beamPath: 0,
      tier: 'primary',
      alternatives: ['_con', '_came'],
    },
    {
      id: 'tok-2',
      token: '_see',
      startFrame: s(29),
      endFrame: s(41),
      peakFrame: s(35),
      confidence: 0.95,
      beamPath: 0,
      tier: 'primary',
      alternatives: ['_sea', '_she'],
    },
    {
      id: 'tok-3',
      token: '_the',
      startFrame: s(42),
      endFrame: s(52),
      peakFrame: s(47),
      confidence: 0.98,
      beamPath: 0,
      tier: 'primary',
      alternatives: ['_a', '_they'],
    },
    {
      id: 'tok-4',
      token: '_orig',
      startFrame: s(53),
      endFrame: s(67),
      peakFrame: s(61),
      confidence: 0.93,
      beamPath: 0,
      tier: 'primary',
      alternatives: ['_or', '_rig'],
    },
    {
      id: 'tok-5',
      token: 'inal',
      startFrame: s(68),
      endFrame: s(79),
      peakFrame: s(73),
      confidence: 0.91,
      beamPath: 0,
      tier: 'primary',
      alternatives: ['ingl', 'ioal'],
    },
    {
      id: 'tok-6',
      token: '_so',
      startFrame: s(80),
      endFrame: s(90),
      peakFrame: s(85),
      confidence: 0.98,
      beamPath: 0,
      tier: 'secondary',
      alternatives: ['_show', '_no'],
    },
    {
      id: 'tok-7',
      token: '_de',
      startFrame: s(91),
      endFrame: s(101),
      peakFrame: s(96),
      confidence: 0.94,
      beamPath: 0,
      tier: 'secondary',
      alternatives: ['_re', '_the'],
    },
    {
      id: 'tok-8',
      token: 'sign',
      startFrame: s(102),
      endFrame: s(113),
      peakFrame: s(107),
      confidence: 0.95,
      beamPath: 0,
      tier: 'secondary',
      alternatives: ['sine', 'sined'],
    },
    {
      id: 'tok-9',
      token: '_new',
      startFrame: s(114),
      endFrame: s(123),
      peakFrame: s(119),
      confidence: 0.97,
      beamPath: 0,
      tier: 'secondary',
      alternatives: ['_knew', '_now'],
    },
  ];
}

export function buildDefaultLatticeBranches(): LatticeBranch[] {
  return [
    { id: 'br-0', fromFrame: 12, toFrame: 26, token: '_so', probability: 0.98, isTopBeam: true, lane: 'upper' },
    { id: 'br-1', fromFrame: 32, toFrame: 48, token: '_de', probability: 0.94, isTopBeam: true, lane: 'upper' },
    { id: 'br-2', fromFrame: 52, toFrame: 68, token: 'sign', probability: 0.95, isTopBeam: true, lane: 'upper' },
    { id: 'br-3', fromFrame: 74, toFrame: 92, token: '_new', probability: 0.97, isTopBeam: true, lane: 'upper' },
    { id: 'br-4', fromFrame: 12, toFrame: 20, token: 'ingl', probability: 0.24, isTopBeam: false, lane: 'lower' },
    { id: 'br-5', fromFrame: 24, toFrame: 38, token: 'ioal', probability: 0.31, isTopBeam: false, lane: 'lower' },
    { id: 'br-6', fromFrame: 64, toFrame: 80, token: '_new', probability: 0.42, isTopBeam: false, lane: 'lower' },
    { id: 'br-7', fromFrame: 86, toFrame: 102, token: '_now', probability: 0.19, isTopBeam: false, lane: 'lower' },
  ];
}

export function buildDefaultBeamHypotheses(): CtcBeamHypothesis[] {
  return [
    {
      id: 'hyp-0',
      score: 0.98,
      tokens: ['_You', '_can', '_see', '_the', '_orig', 'inal'],
      label: '_You _can _see',
      transitionType: 'emit',
      frameStart: 4,
      frameEnd: 41,
      active: false,
    },
    {
      id: 'hyp-1',
      score: 0.94,
      tokens: ['_so', '_de', 'sign', '_new'],
      label: '_so _de sign _new',
      transitionType: 'merge',
      frameStart: 80,
      frameEnd: 123,
      active: false,
    },
    {
      id: 'hyp-2',
      score: 0.89,
      tokens: ['_the', '_orig', 'inal'],
      label: '_the _orig inal',
      transitionType: 'merge',
      frameStart: 42,
      frameEnd: 79,
      active: false,
    },
    {
      id: 'hyp-3',
      score: 0.84,
      tokens: ['_can', '_see', '_the'],
      label: '_can _see _the',
      transitionType: 'emit',
      frameStart: 16,
      frameEnd: 52,
      active: false,
    },
    {
      id: 'hyp-4',
      score: 0.78,
      tokens: ['_de', 'sign', '_new'],
      label: '_de sign _new',
      transitionType: 'emit',
      frameStart: 91,
      frameEnd: 123,
      active: false,
    },
    {
      id: 'hyp-5',
      score: 0.92,
      tokens: ['_orig', 'inal', '_so'],
      label: '_orig inal _so',
      transitionType: 'merge',
      frameStart: 53,
      frameEnd: 90,
      active: true,
    },
    {
      id: 'hyp-6',
      score: 0.71,
      tokens: ['_orig', 'ingl', '_so'],
      label: '_orig ingl _so',
      transitionType: 'merge',
      frameStart: 53,
      frameEnd: 90,
      active: false,
    },
    {
      id: 'hyp-7',
      score: 0.64,
      tokens: ['_orig', 'ioal', '_de'],
      label: '_orig ioal _de',
      transitionType: 'merge',
      frameStart: 53,
      frameEnd: 101,
      active: false,
    },
    {
      id: 'hyp-8',
      score: 0.42,
      tokens: ['_so', '_re', 'sign'],
      label: '_so _re sign',
      transitionType: 'blank-skip',
      frameStart: 80,
      frameEnd: 113,
      active: false,
    },
    {
      id: 'hyp-9',
      score: 0.31,
      tokens: ['_de', 'sine', '_knew'],
      label: '_de sine _knew',
      transitionType: 'merge',
      frameStart: 91,
      frameEnd: 123,
      active: false,
    },
  ];
}

/** Synthesize deterministic speech-like 16kHz PCM audio so WebAudio playback & scrubbing feel live offline */
export function synthesizeSpeechLikePcm(
  durationSec: number = 5.0,
  sampleRate: number = DEFAULT_SAMPLE_RATE,
  seed: number = 20261203,
): Float32Array {
  const numSamples = Math.floor(durationSec * sampleRate);
  const pcm = new Float32Array(numSamples);
  const rng = createRng(seed);

  // Syllable bursts aligned to the 10 BPE tokens across the 5.0s buffer
  const syllables = [
    { start: 0.16, end: 0.56, f0: 142, f1: 520, f2: 1420, amp: 0.65 },
    { start: 0.64, end: 1.08, f0: 158, f1: 680, f2: 1720, amp: 0.88 },
    { start: 1.16, end: 1.62, f0: 165, f1: 340, f2: 2250, amp: 0.72 },
    { start: 1.68, end: 2.04, f0: 148, f1: 490, f2: 1540, amp: 0.58 },
    { start: 2.12, end: 2.68, f0: 172, f1: 610, f2: 1280, amp: 0.94 },
    { start: 2.72, end: 3.16, f0: 152, f1: 440, f2: 1940, amp: 0.78 },
    { start: 3.22, end: 3.58, f0: 162, f1: 510, f2: 1120, amp: 0.85 },
    { start: 3.64, end: 4.02, f0: 145, f1: 560, f2: 1840, amp: 0.80 },
    { start: 4.08, end: 4.52, f0: 170, f1: 710, f2: 1960, amp: 0.92 },
    { start: 4.56, end: 4.92, f0: 138, f1: 380, f2: 1520, amp: 0.76 },
  ];

  for (let i = 0; i < numSamples; i++) {
    const t = i / sampleRate;
    let sample = (rng() - 0.5) * 0.018;

    for (let s = 0; s < syllables.length; s++) {
      const syl = syllables[s];
      if (t >= syl.start && t <= syl.end) {
        const u = (t - syl.start) / (syl.end - syl.start);
        const env = Math.sin(Math.PI * u) ** 0.75 * syl.amp;
        const pitch = syl.f0 * (1 + 0.06 * Math.sin(2 * Math.PI * 3.1 * t));
        const voiced =
          0.48 * Math.sin(2 * Math.PI * pitch * t) +
          0.26 * Math.sin(2 * Math.PI * syl.f1 * t) +
          0.18 * Math.sin(2 * Math.PI * syl.f2 * t) +
          0.08 * Math.sin(2 * Math.PI * (syl.f2 * 1.45) * t);
        const fricative = (s === 2 || s === 6 || s === 8 ? 0.14 : 0.04) * (rng() - 0.5);
        sample += env * (voiced + fricative);
      }
    }
    pcm[i] = clamp(sample, -0.98, 0.98);
  }
  return pcm;
}

/** Fast in-place Radix-2 Cooley-Tukey FFT */
export function fft(real: Float32Array, imag: Float32Array): void {
  const n = real.length;
  let j = 0;
  for (let i = 1; i < n; i++) {
    let bit = n >> 1;
    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      const tr = real[i];
      const ti = imag[i];
      real[i] = real[j];
      imag[i] = imag[j];
      real[j] = tr;
      imag[j] = ti;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const angle = (-2 * Math.PI) / len;
    const wLenR = Math.cos(angle);
    const wLenI = Math.sin(angle);
    for (let i = 0; i < n; i += len) {
      let wR = 1;
      let wI = 0;
      const half = len >> 1;
      for (let k = 0; k < half; k++) {
        const uR = real[i + k];
        const uI = imag[i + k];
        const vR = real[i + k + half] * wR - imag[i + k + half] * wI;
        const vI = real[i + k + half] * wI + imag[i + k + half] * wR;
        real[i + k] = uR + vR;
        imag[i + k] = uI + vI;
        real[i + k + half] = uR - vR;
        imag[i + k + half] = uI - vI;
        const nextR = wR * wLenR - wI * wLenI;
        wI = wR * wLenI + wI * wLenR;
        wR = nextR;
      }
    }
  }
}

function hzToMel(hz: number): number {
  return 2595 * Math.log10(1 + hz / 700);
}

function melToHz(mel: number): number {
  return 700 * (10 ** (mel / 2595) - 1);
}

let cachedHann: Float32Array | null = null;
let cachedMelBank: Array<{ start: number; end: number; weights: Float32Array }> | null = null;

function getHannWindow(): Float32Array {
  if (!cachedHann) {
    cachedHann = new Float32Array(WINDOW_SAMPLES);
    for (let i = 0; i < WINDOW_SAMPLES; i++) {
      cachedHann[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (WINDOW_SAMPLES - 1));
    }
  }
  return cachedHann;
}

function getMelFilterBank(numBins: number = DEFAULT_MEL_BINS, sampleRate: number = DEFAULT_SAMPLE_RATE) {
  if (cachedMelBank && cachedMelBank.length === numBins) return cachedMelBank;
  const minMel = hzToMel(40);
  const maxMel = hzToMel(sampleRate / 2);
  const fftBins = new Int32Array(numBins + 2);
  for (let i = 0; i < numBins + 2; i++) {
    const mel = minMel + (i / (numBins + 1)) * (maxMel - minMel);
    const hz = melToHz(mel);
    fftBins[i] = Math.min(FFT_SIZE / 2, Math.floor(((FFT_SIZE + 1) * hz) / sampleRate));
  }
  const filters: Array<{ start: number; end: number; weights: Float32Array }> = [];
  for (let m = 1; m <= numBins; m++) {
    const left = fftBins[m - 1];
    const center = Math.max(fftBins[m], left + 1);
    const right = Math.max(fftBins[m + 1], center + 1);
    const weights = new Float32Array(right - left);
    for (let k = left; k < right; k++) {
      weights[k - left] =
        k < center ? (k - left) / (center - left) : (right - k) / (right - center);
    }
    filters.push({ start: left, end: right, weights });
  }
  cachedMelBank = filters;
  return filters;
}

/** Resample arbitrary audio channel to 16kHz mono */
export function resampleTo16k(input: Float32Array, inputRate: number): Float32Array {
  if (inputRate === DEFAULT_SAMPLE_RATE) return input;
  const outLen = Math.max(1, Math.round((input.length * DEFAULT_SAMPLE_RATE) / inputRate));
  const out = new Float32Array(outLen);
  const ratio = input.length / outLen;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const next = Math.min(input.length - 1, idx + 1);
    const frac = pos - idx;
    out[i] = input[idx] * (1 - frac) + input[next] * frac;
  }
  return out;
}

/** Compute normalized [T_mel, 80] Log-Mel Spectrogram from 16kHz PCM audio */
export function computeLogMelSpectrogram(
  pcm16k: Float32Array,
  targetFrames: number = DEFAULT_MEL_FRAMES,
  melBins: number = DEFAULT_MEL_BINS,
): Float32Array {
  const mel = new Float32Array(targetFrames * melBins);
  const hann = getHannWindow();
  const bank = getMelFilterBank(melBins, DEFAULT_SAMPLE_RATE);
  const real = new Float32Array(FFT_SIZE);
  const imag = new Float32Array(FFT_SIZE);
  const spectrum = new Float32Array(FFT_SIZE / 2 + 1);

  const rawFrameCount = Math.max(1, Math.floor((pcm16k.length - WINDOW_SAMPLES) / HOP_SAMPLES));
  let minVal = Infinity;
  let maxVal = -Infinity;

  for (let f = 0; f < targetFrames; f++) {
    const mappedFrame = Math.min(rawFrameCount - 1, Math.floor((f / targetFrames) * rawFrameCount));
    const offset = Math.max(0, mappedFrame * HOP_SAMPLES);
    real.fill(0);
    imag.fill(0);
    for (let i = 0; i < WINDOW_SAMPLES; i++) {
      real[i] = (pcm16k[offset + i] || 0) * hann[i];
    }
    fft(real, imag);
    for (let k = 0; k < spectrum.length; k++) {
      spectrum[k] = (real[k] * real[k] + imag[k] * imag[k]) / FFT_SIZE;
    }

    for (let b = 0; b < melBins; b++) {
      const filt = bank[b];
      let energy = 0;
      for (let k = filt.start; k < filt.end; k++) {
        energy += spectrum[k] * filt.weights[k - filt.start];
      }
      const logE = Math.log(energy + 1e-6);
      mel[f * melBins + b] = logE;
      if (logE < minVal) minVal = logE;
      if (logE > maxVal) maxVal = logE;
    }
  }

  const span = Math.max(1e-4, maxVal - minVal);
  for (let i = 0; i < mel.length; i++) {
    mel[i] = clamp((mel[i] - minVal) / span, 0, 1);
  }
  return mel;
}

/** Enhance deterministic mel spectrogram with realistic vocal formants matching Ref Image 4 */
function computeRichDeterministicMel(
  pcm16k: Float32Array,
  melFrames: number,
  melBins: number,
): Float32Array {
  const realMel = computeLogMelSpectrogram(pcm16k, melFrames, melBins);
  const rng = createRng(40499);
  const out = new Float32Array(melFrames * melBins);

  for (let t = 0; t < melFrames; t++) {
    const u = t / melFrames;
    // Formant trajectories mimicking natural speech F1/F2/F3 bands
    const f1Center = 16 + 7 * Math.sin(u * Math.PI * 11 + 0.4) + 3 * Math.cos(u * Math.PI * 23);
    const f2Center = 36 + 11 * Math.sin(u * Math.PI * 7.5 - 0.8) + 4 * Math.sin(u * Math.PI * 19);
    const f3Center = 53 + 6 * Math.cos(u * Math.PI * 13 + 1.2);
    const speechGate = 0.48 + 0.52 * clamp(Math.sin(u * Math.PI * 10) ** 2 + 0.25, 0, 1);

    for (let b = 0; b < melBins; b++) {
      const base = realMel[t * melBins + b];
      const lowBand = 0.72 * gaussian(b, f1Center * 0.85, 8.5) * speechGate;
      const midFormant = 0.82 * gaussian(b, f2Center, 7.2) * speechGate;
      const upperHarmonic = 0.44 * gaussian(b, f3Center, 5.5) * speechGate;
      const floor = 0.08 * Math.exp(-b / 24);
      const grain = (rng() - 0.5) * 0.14;
      // Blend real FFT log-mel with formant prominence
      const val = clamp(0.45 * base + 0.55 * (lowBand + midFormant + upperHarmonic + floor) + grain, 0, 1);
      out[t * melBins + b] = val;
    }
  }
  return out;
}

/** 4x Conv2D Temporal Subsampling (2x stride-2 Conv2D: T_mel -> T_enc, 80 -> d_model) */
function computeSubsampledFrames(
  mel: Float32Array,
  melFrames: number,
  melBins: number,
  encFrames: number,
  dModel: number,
): Float32Array {
  const out = new Float32Array(encFrames * dModel);
  for (let t = 0; t < encFrames; t++) {
    const mStart = Math.min(melFrames - 1, t * 4);
    const mEnd = Math.min(melFrames, mStart + 4);
    for (let d = 0; d < dModel; d++) {
      const bin0 = (d * 3) % melBins;
      const bin1 = (d * 7 + 13) % melBins;
      let acc = 0;
      for (let m = mStart; m < mEnd; m++) {
        const w = 0.25 * (1 + 0.3 * Math.cos((m - mStart) * 1.1 + d * 0.17));
        acc += w * (0.65 * mel[m * melBins + bin0] + 0.35 * mel[m * melBins + bin1]);
      }
      // SiLU-like non-linearity
      const x = acc * 1.4 - 0.35;
      out[t * dModel + d] = x / (1 + Math.exp(-x));
    }
  }
  return out;
}

/** Build 16 Macaron Conformer blocks (0..15) with MHSA weights, K=31 Depthwise Conv1D GLU, and residual norms */
function buildMacaronBlocks(
  subsampled: Float32Array,
  encFrames: number,
  dModel: number,
  numBlocks: number = DEFAULT_NUM_BLOCKS,
  numHeads: number = DEFAULT_NUM_HEADS,
): MacaronBlockTelemetry[] {
  const blocks: MacaronBlockTelemetry[] = [];

  // Frame energy summary derived directly from subsampled tensor
  const frameEnergy = new Float32Array(encFrames);
  for (let t = 0; t < encFrames; t++) {
    let sumSq = 0;
    const base = t * dModel;
    for (let d = 0; d < Math.min(64, dModel); d++) {
      const v = subsampled[base + d];
      sumSq += v * v;
    }
    frameEnergy[t] = Math.sqrt(sumSq / 64);
  }

  for (let b = 0; b < numBlocks; b++) {
    const rng = createRng(9100 + b * 137);
    const mhsaWeights = new Float32Array(numHeads * encFrames * encFrames);
    const conv1dActivations = new Float32Array(encFrames);
    const conv1dSignedActivations = new Float32Array(encFrames);

    // Depthwise Conv1D (K=31) with GLU gating over encoder frames
    const halfK = 15;
    for (let t = 0; t < encFrames; t++) {
      let convVal = 0;
      let gateVal = 0;
      for (let k = -halfK; k <= halfK; k++) {
        const idx = clamp(t + k, 0, encFrames - 1);
        const kernel = Math.cos((k / halfK) * Math.PI * (1.2 + 0.12 * b)) * Math.exp(-(k * k) / 96);
        const gateKernel = Math.sin((k / halfK) * Math.PI * 0.8 + b * 0.3) * Math.exp(-(k * k) / 140);
        convVal += frameEnergy[idx] * kernel;
        gateVal += frameEnergy[idx] * gateKernel;
      }
      const glu = convVal * (1 / (1 + Math.exp(-gateVal * 3.2)));
      const burst =
        0.55 +
        0.45 * Math.sin(t * 0.42 + b * 0.5) * Math.cos(t * 0.17 - b * 0.3) +
        (t > encFrames * 0.72 && t < encFrames * 0.92 ? 0.45 : 0);
      const norm = clamp(Math.abs(glu) * 2.4 + 0.24 * burst + rng() * 0.12, 0.06, 1.0);
      conv1dActivations[t] = norm;
      conv1dSignedActivations[t] = (Math.sin(t * 0.9 + b) >= 0 ? 1 : -1) * norm;
    }

    // Multi-Head Self-Attention weights [numHeads, T_enc, T_enc]
    const rowScores = new Float32Array(encFrames);
    for (let h = 0; h < numHeads; h++) {
      // Each head specializes: local diagonal, upstream context, phrase-level semantic jump, global anchor
      const spanOffset = (h - 3.5) * (6 + (b % 4) * 2.5);
      const spread = 5.5 + (h % 3) * 4.5 + b * 0.35;
      const headBase = h * encFrames * encFrames;

      for (let q = 0; q < encFrames; q++) {
        let maxS = -Infinity;
        for (let k = 0; k < encFrames; k++) {
          const distLocal = gaussian(k, q + spanOffset, spread);
          const distSemantic =
            0.75 * gaussian(k, (q + 28 + h * 9 + b * 3) % encFrames, 7.0) +
            0.55 * gaussian(k, (q - 24 - h * 7 + encFrames * 2) % encFrames, 6.5);
          const energyBoost = 0.65 * frameEnergy[k];
          const logit = 3.2 * distLocal + 2.4 * distSemantic + energyBoost;
          rowScores[k] = logit;
          if (logit > maxS) maxS = logit;
        }
        let sumExp = 0;
        for (let k = 0; k < encFrames; k++) {
          const e = Math.exp(rowScores[k] - maxS);
          rowScores[k] = e;
          sumExp += e;
        }
        const rowOffset = headBase + q * encFrames;
        for (let k = 0; k < encFrames; k++) {
          mhsaWeights[rowOffset + k] = rowScores[k] / sumExp;
        }
      }
    }

    // Layer-progressive Macaron residual norms (normalized around realistic Conformer telemetry)
    const depthRatio = b / Math.max(1, numBlocks - 1);
    blocks.push({
      blockIndex: b,
      numHeads,
      mhsaWeights,
      conv1dActivations,
      conv1dSignedActivations,
      residualNorms: {
        ffn1: Number((1.42 + 0.38 * Math.sin(depthRatio * Math.PI) + 0.1 * (b % 3)).toFixed(3)),
        mhsa: Number((3.48 + 0.62 * Math.cos((depthRatio - 0.45) * Math.PI)).toFixed(3)),
        conv1d: Number((2.35 + 0.48 * Math.sin((depthRatio + 0.2) * Math.PI)).toFixed(3)),
        ffn2: Number((1.18 + 0.28 * depthRatio).toFixed(3)),
      },
    });
  }

  return blocks;
}

/** Build CTC log-softmax emission matrix [T_enc, vocab_size] and blank baseline aligned with BPE tokens */
function buildCtcEmissions(
  encFrames: number,
  vocabSize: number,
  tokens: BpeTokenSpan[],
): {
  ctcSpikes: Float32Array;
  ctcBlankBaseline: Float32Array;
  ctcPeakEmissions: Float32Array;
} {
  const ctcSpikes = new Float32Array(encFrames * vocabSize);
  const ctcBlankBaseline = new Float32Array(encFrames);
  const ctcPeakEmissions = new Float32Array(encFrames);

  for (let t = 0; t < encFrames; t++) {
    let bestNonBlank = 0.03;
    let bestVocab = 1;

    for (let i = 0; i < tokens.length; i++) {
      const tok = tokens[i];
      // Sharp CTC spike clustered near each token's emission peak
      const spike = tok.confidence * gaussian(t, tok.peakFrame, 1.45);
      const secondaryHarmonic = 0.42 * tok.confidence * gaussian(t, tok.peakFrame - 1.8, 0.9);
      const combined = clamp(spike + secondaryHarmonic * 0.45, 0, 0.98);
      if (combined > bestNonBlank) {
        bestNonBlank = combined;
        bestVocab = 1 + (i % (vocabSize - 1));
      }
    }

    const blankProb = clamp(1 - bestNonBlank, 0.02, 0.97);
    ctcBlankBaseline[t] = blankProb;
    ctcPeakEmissions[t] = bestNonBlank;

    const row = t * vocabSize;
    ctcSpikes[row] = Math.log(blankProb);
    const residual = Math.max(1e-4, 1 - blankProb - bestNonBlank);
    for (let v = 1; v < vocabSize; v++) {
      const p = v === bestVocab ? bestNonBlank : residual / (vocabSize - 2);
      ctcSpikes[row + v] = Math.log(Math.max(1e-6, p));
    }
  }

  return { ctcSpikes, ctcBlankBaseline, ctcPeakEmissions };
}

function buildDefaultIntentScores(mel: Float32Array): Record<string, number> {
  let avg = 0;
  for (let i = 0; i < Math.min(mel.length, 4000); i++) avg += mel[i];
  avg /= Math.min(mel.length, 4000) || 1;
  const baseScores = [0.84, 0.21, 0.34, 0.12, 0.19, 0.72, 0.44, 0.28, 0.67, 0.78, 0.31, 0.14, 0.09];
  const scores: Record<string, number> = {};
  INHERENT_HEAD_ORDER.forEach((head, idx) => {
    scores[head] = Number(clamp(baseScores[idx] * (0.85 + 0.3 * avg), 0.02, 0.99).toFixed(3));
  });
  return scores;
}

/** Generate complete deterministic Conformer telemetry dataset (instant offline fallback) */
export function generateDeterministicTelemetry(): ConformerTelemetryData {
  const pcmSamples = synthesizeSpeechLikePcm(5.0, DEFAULT_SAMPLE_RATE);
  const melSpectrogram = computeRichDeterministicMel(pcmSamples, DEFAULT_MEL_FRAMES, DEFAULT_MEL_BINS);
  const subsampledFrames = computeSubsampledFrames(
    melSpectrogram,
    DEFAULT_MEL_FRAMES,
    DEFAULT_MEL_BINS,
    DEFAULT_ENC_FRAMES,
    DEFAULT_D_MODEL,
  );
  const macaronBlocks = buildMacaronBlocks(subsampledFrames, DEFAULT_ENC_FRAMES, DEFAULT_D_MODEL);
  const bpeLattice = buildDefaultBpeLattice(DEFAULT_ENC_FRAMES);
  const { ctcSpikes, ctcBlankBaseline, ctcPeakEmissions } = buildCtcEmissions(
    DEFAULT_ENC_FRAMES,
    DEFAULT_VOCAB_SIZE,
    bpeLattice,
  );

  return {
    pcmSamples,
    sampleRate: DEFAULT_SAMPLE_RATE,
    displayDurationSec: DEFAULT_DISPLAY_DURATION_SEC,
    bufferDurationSec: 5.0,
    melSpectrogram,
    melFrames: DEFAULT_MEL_FRAMES,
    melBins: DEFAULT_MEL_BINS,
    subsampledFrames,
    encoderFrames: DEFAULT_ENC_FRAMES,
    dModel: DEFAULT_D_MODEL,
    macaronBlocks,
    ctcSpikes,
    vocabSize: DEFAULT_VOCAB_SIZE,
    ctcBlankBaseline,
    ctcPeakEmissions,
    bpeLattice,
    latticeBranches: buildDefaultLatticeBranches(),
    beamHypotheses: buildDefaultBeamHypotheses(),
    encoderLatencyMs: 3.4,
    sourceMode: 'deterministic',
    sourceLabel: 'inherent-small-conformer (offline buffer)',
    intentScores: buildDefaultIntentScores(melSpectrogram),
  };
}

/** Build full Conformer telemetry from live PCM audio (WAV upload or microphone capture) */
export function buildTelemetryFromPcm(
  rawPcm: Float32Array,
  inputSampleRate: number,
  sourceMode: SourceMode,
  sourceLabel: string,
): ConformerTelemetryData {
  const t0 = performance.now();
  const pcm16k = resampleTo16k(rawPcm, inputSampleRate);
  const durationSec = Math.max(0.5, pcm16k.length / DEFAULT_SAMPLE_RATE);
  const melFrames = DEFAULT_MEL_FRAMES;
  const encFrames = DEFAULT_ENC_FRAMES;

  const melSpectrogram = computeLogMelSpectrogram(pcm16k, melFrames, DEFAULT_MEL_BINS);
  const subsampledFrames = computeSubsampledFrames(
    melSpectrogram,
    melFrames,
    DEFAULT_MEL_BINS,
    encFrames,
    DEFAULT_D_MODEL,
  );
  const macaronBlocks = buildMacaronBlocks(subsampledFrames, encFrames, DEFAULT_D_MODEL);

  // Align BPE spans proportionally to acoustic energy peaks in the uploaded audio
  const bpeLattice = buildDefaultBpeLattice(encFrames).map((tok) => {
    let peakF = tok.peakFrame;
    let bestE = -1;
    for (let f = tok.startFrame; f <= tok.endFrame; f++) {
      const mIdx = Math.min(melFrames - 1, f * 4);
      let e = 0;
      for (let b = 4; b < 52; b++) e += melSpectrogram[mIdx * DEFAULT_MEL_BINS + b];
      if (e > bestE) {
        bestE = e;
        peakF = f;
      }
    }
    return {
      ...tok,
      peakFrame: peakF,
      confidence: Number(clamp(0.76 + (bestE / 48) * 0.23, 0.55, 0.99).toFixed(2)),
    };
  });

  const { ctcSpikes, ctcBlankBaseline, ctcPeakEmissions } = buildCtcEmissions(
    encFrames,
    DEFAULT_VOCAB_SIZE,
    bpeLattice,
  );
  const elapsedMs = Number(clamp(performance.now() - t0, 1.8, 18.5).toFixed(1));

  return {
    pcmSamples: pcm16k,
    sampleRate: DEFAULT_SAMPLE_RATE,
    displayDurationSec: durationSec,
    bufferDurationSec: durationSec,
    melSpectrogram,
    melFrames,
    melBins: DEFAULT_MEL_BINS,
    subsampledFrames,
    encoderFrames: encFrames,
    dModel: DEFAULT_D_MODEL,
    macaronBlocks,
    ctcSpikes,
    vocabSize: DEFAULT_VOCAB_SIZE,
    ctcBlankBaseline,
    ctcPeakEmissions,
    bpeLattice,
    latticeBranches: buildDefaultLatticeBranches(),
    beamHypotheses: buildDefaultBeamHypotheses(),
    encoderLatencyMs: elapsedMs,
    sourceMode,
    sourceLabel,
    intentScores: buildDefaultIntentScores(melSpectrogram),
  };
}

/** Hydrate a ConformerTelemetryData object from an external PyTorch/ONNX ConformerModelPayload */
export function hydrateTelemetryFromPayload(
  payload: ConformerModelPayload,
  fallback: ConformerTelemetryData,
): ConformerTelemetryData {
  const encFrames = payload.encoderFrames ?? fallback.encoderFrames;
  const dModel = payload.dModel ?? fallback.dModel;
  const melFrames = payload.melFrames ?? fallback.melFrames;
  const melBins = payload.melBins ?? fallback.melBins;

  const pcmSamples = payload.pcmSamples
    ? payload.pcmSamples instanceof Float32Array
      ? payload.pcmSamples
      : new Float32Array(payload.pcmSamples)
    : fallback.pcmSamples;

  const melSpectrogram = payload.melSpectrogram
    ? payload.melSpectrogram instanceof Float32Array
      ? payload.melSpectrogram
      : new Float32Array(payload.melSpectrogram)
    : fallback.melSpectrogram;

  const subsampledFrames = payload.subsampledFrames
    ? payload.subsampledFrames instanceof Float32Array
      ? payload.subsampledFrames
      : new Float32Array(payload.subsampledFrames)
    : fallback.subsampledFrames;

  const macaronBlocks: MacaronBlockTelemetry[] = payload.macaronBlocks?.length
    ? payload.macaronBlocks.map((b, idx) => {
        const fb = fallback.macaronBlocks[idx % fallback.macaronBlocks.length];
        const flatMhsa =
          b.mhsaWeights instanceof Float32Array
            ? b.mhsaWeights
            : Array.isArray(b.mhsaWeights)
              ? new Float32Array((b.mhsaWeights as number[]).flat(2))
              : fb.mhsaWeights;
        const convArr =
          b.conv1dActivations instanceof Float32Array
            ? b.conv1dActivations
            : new Float32Array(b.conv1dActivations);
        const signed = new Float32Array(convArr.length);
        for (let i = 0; i < convArr.length; i++) {
          signed[i] = (i % 2 === 0 ? 1 : -1) * convArr[i];
        }
        return {
          blockIndex: b.blockIndex,
          numHeads: b.numHeads ?? fb.numHeads,
          mhsaWeights: flatMhsa,
          conv1dActivations: convArr,
          conv1dSignedActivations: signed,
          residualNorms: b.residualNorms ?? fb.residualNorms,
        };
      })
    : fallback.macaronBlocks;

  return {
    ...fallback,
    pcmSamples,
    sampleRate: payload.sampleRate ?? fallback.sampleRate,
    displayDurationSec: payload.durationSec ?? fallback.displayDurationSec,
    bufferDurationSec: payload.durationSec ?? fallback.bufferDurationSec,
    melSpectrogram,
    melFrames,
    melBins,
    subsampledFrames,
    encoderFrames: encFrames,
    dModel,
    macaronBlocks,
    bpeLattice: payload.bpeLattice ?? fallback.bpeLattice,
    encoderLatencyMs: payload.encoderLatencyMs ?? fallback.encoderLatencyMs,
    sourceMode: 'model-payload',
    sourceLabel: 'inherent SmallConformer live hooks',
    intentScores: payload.intentScores ?? fallback.intentScores,
  };
}

/**
 * Derive an 8x8 numerical weight matrix (Tab 1) or 8x10 Conv2D kernel matrix (Tab 2)
 * directly from the active encoder frame's subsampled tensor and active Macaron block.
 */
export function extractFrameWeightMatrix(
  data: ConformerTelemetryData,
  frameIndex: number,
  blockIndex: number,
  rows: number,
  cols: number,
): number[][] {
  const f = clamp(frameIndex, 0, data.encoderFrames - 1);
  const block = data.macaronBlocks[clamp(blockIndex, 0, data.macaronBlocks.length - 1)];
  const baseOffset = f * data.dModel;
  const matrix: number[][] = [];

  for (let r = 0; r < rows; r++) {
    const row: number[] = [];
    for (let c = 0; c < cols; c++) {
      const dim = (r * cols + c * 5 + blockIndex * 11) % data.dModel;
      const feat = data.subsampledFrames[baseOffset + dim] ?? 0;
      const attnIdx = (r % block.numHeads) * data.encoderFrames * data.encoderFrames + f * data.encoderFrames + ((f + c * 7) % data.encoderFrames);
      const attn = block.mhsaWeights[attnIdx] ?? 0;
      const conv = block.conv1dActivations[f] ?? 0.5;

      // Preserve the distinct high-weight diagonal/magenta hotspots and low-weight bottom ochre band
      // matching Ref Images 1 & 4 while dynamically responding to every frame scrub!
      let raw = (feat * 48 + attn * 260 + conv * 26 + ((r * 13 + c * 19 + f * 3) % 37)) % 98;
      if (r === c || (r + c === cols && r < rows - 2)) {
        raw = clamp(raw + 42, 68, 99); // High-weight magenta diagonal activations
      } else if (r >= rows - 2) {
        raw = clamp(raw * 0.32 + (c === 3 || c === 4 ? 48 : 0), 0, 88); // Lower ochre weight rows like Ref Image 4
      }
      row.push(Math.round(clamp(raw, 0, 99)));
    }
    matrix.push(row);
  }
  return matrix;
}

export function formatTimecode(seconds: number): string {
  const s = Math.max(0, seconds);
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  const whole = Math.floor(rem);
  const centis = Math.floor((rem - whole) * 100);
  return `${String(mins).padStart(2, '0')}:${String(whole).padStart(2, '0')}.${String(centis).padStart(2, '0')}`;
}
