import type {
  ConformerModelPayload,
  ConformerTelemetryData,
  MacaronBlockTelemetry,
  SourceMode,
} from '../types/conformer';

export const DEFAULT_SAMPLE_RATE = 16000;
export const DEFAULT_MEL_BINS = 80;

const FFT_SIZE = 512;
const WINDOW_SAMPLES = 400; // 25ms @ 16kHz
const HOP_SAMPLES = 160; // 10ms @ 16kHz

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

function getMelFilterBank(
  numBins: number = DEFAULT_MEL_BINS,
  sampleRate: number = DEFAULT_SAMPLE_RATE,
) {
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
  if (input.length === 0) return new Float32Array(0);
  if (inputRate === DEFAULT_SAMPLE_RATE) return new Float32Array(input);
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

/** Create an honest empty telemetry state before any audio or JSON is loaded */
export function createEmptyTelemetry(): ConformerTelemetryData {
  return {
    pcmSamples: new Float32Array(0),
    sampleRate: DEFAULT_SAMPLE_RATE,
    displayDurationSec: 0,
    bufferDurationSec: 0,
    melSpectrogram: new Float32Array(0),
    melFrames: 0,
    melBins: DEFAULT_MEL_BINS,
    frameRmsDb: new Float32Array(0),
    strideFrameEnergy: new Float32Array(0),
    subsampledFrames: new Float32Array(0),
    encoderFrames: 0,
    dModel: 0,
    macaronBlocks: [],
    ctcSpikes: new Float32Array(0),
    vocabSize: 0,
    ctcBlankBaseline: new Float32Array(0),
    ctcPeakEmissions: new Float32Array(0),
    bpeLattice: [],
    beamHypotheses: [],
    intentTimeline: [],
    wordLattice: [],
    encoderLatencyMs: null,
    sourceMode: 'empty',
    sourceLabel: 'No audio loaded',
    intentScores: {},
  };
}

/** Compute real normalized [T_mel, 80] Log-Mel Spectrogram and per-frame RMS dBFS from 16kHz PCM */
export function computeLogMelAndAcoustics(
  pcm16k: Float32Array,
  melBins: number = DEFAULT_MEL_BINS,
): {
  melSpectrogram: Float32Array;
  melFrames: number;
  frameRmsDb: Float32Array;
  strideFrameEnergy: Float32Array;
  encoderFrames: number;
} {
  if (pcm16k.length === 0) {
    return {
      melSpectrogram: new Float32Array(0),
      melFrames: 0,
      frameRmsDb: new Float32Array(0),
      strideFrameEnergy: new Float32Array(0),
      encoderFrames: 0,
    };
  }

  const rawFrameCount = Math.max(1, Math.floor(Math.max(0, pcm16k.length - WINDOW_SAMPLES) / HOP_SAMPLES) + 1);
  // Cap display grid at 1500 frames (15s at 10ms) to keep canvas rendering crisp on long files
  const melFrames = Math.min(1500, rawFrameCount);
  const mel = new Float32Array(melFrames * melBins);
  const frameRmsDb = new Float32Array(melFrames);

  const hann = getHannWindow();
  const bank = getMelFilterBank(melBins, DEFAULT_SAMPLE_RATE);
  const real = new Float32Array(FFT_SIZE);
  const imag = new Float32Array(FFT_SIZE);
  const spectrum = new Float32Array(FFT_SIZE / 2 + 1);

  let minVal = Infinity;
  let maxVal = -Infinity;

  for (let f = 0; f < melFrames; f++) {
    const mappedFrame = Math.min(rawFrameCount - 1, Math.floor((f / melFrames) * rawFrameCount));
    const offset = Math.max(0, mappedFrame * HOP_SAMPLES);

    real.fill(0);
    imag.fill(0);
    let sqSum = 0;
    for (let i = 0; i < WINDOW_SAMPLES; i++) {
      const s = pcm16k[offset + i] || 0;
      sqSum += s * s;
      real[i] = s * hann[i];
    }
    const rms = Math.sqrt(sqSum / WINDOW_SAMPLES);
    frameRmsDb[f] = rms > 1e-6 ? Math.max(-96, 20 * Math.log10(rms)) : -96;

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

  const span = maxVal - minVal;
  if (span > 1e-6) {
    for (let i = 0; i < mel.length; i++) {
      mel[i] = Math.max(0, Math.min(1, (mel[i] - minVal) / span));
    }
  } else {
    mel.fill(0);
  }

  // Real 4x time-strided frame energy grouping (4 x 10ms mel frames = 40ms Conformer stride)
  const encoderFrames = Math.max(1, Math.ceil(melFrames / 4));
  const strideFrameEnergy = new Float32Array(encoderFrames);
  for (let ef = 0; ef < encoderFrames; ef++) {
    const mStart = ef * 4;
    const mEnd = Math.min(melFrames, mStart + 4);
    let sum = 0;
    let count = 0;
    for (let mf = mStart; mf < mEnd; mf++) {
      const base = mf * melBins;
      for (let b = 0; b < melBins; b++) {
        sum += mel[base + b];
        count++;
      }
    }
    strideFrameEnergy[ef] = count > 0 ? sum / count : 0;
  }

  return { melSpectrogram: mel, melFrames, frameRmsDb, strideFrameEnergy, encoderFrames };
}

/** Build real DSP telemetry from live PCM audio (WAV upload or microphone capture). Zero fake tensors. */
export function buildTelemetryFromPcm(
  rawPcm: Float32Array,
  inputSampleRate: number,
  sourceMode: SourceMode,
  sourceLabel: string,
): ConformerTelemetryData {
  const pcm16k = resampleTo16k(rawPcm, inputSampleRate);
  if (pcm16k.length === 0) {
    return createEmptyTelemetry();
  }
  const durationSec = pcm16k.length / DEFAULT_SAMPLE_RATE;
  const { melSpectrogram, melFrames, frameRmsDb, strideFrameEnergy, encoderFrames } =
    computeLogMelAndAcoustics(pcm16k, DEFAULT_MEL_BINS);

  return {
    pcmSamples: pcm16k,
    sampleRate: DEFAULT_SAMPLE_RATE,
    displayDurationSec: durationSec,
    bufferDurationSec: durationSec,
    melSpectrogram,
    melFrames,
    melBins: DEFAULT_MEL_BINS,
    frameRmsDb,
    strideFrameEnergy,
    subsampledFrames: new Float32Array(0),
    encoderFrames,
    dModel: 0,
    macaronBlocks: [],
    ctcSpikes: new Float32Array(0),
    vocabSize: 0,
    ctcBlankBaseline: new Float32Array(0),
    ctcPeakEmissions: new Float32Array(0),
    bpeLattice: [],
    beamHypotheses: [],
    intentTimeline: [],
    wordLattice: [],
    encoderLatencyMs: null,
    sourceMode,
    sourceLabel,
    intentScores: {},
  };
}

/** Hydrate ConformerTelemetryData strictly from an uploaded PyTorch/ONNX JSON payload (no fake fallbacks) */
export function hydrateTelemetryFromPayload(
  payload: ConformerModelPayload,
  sourceLabel: string = 'PyTorch telemetry JSON',
): ConformerTelemetryData {
  const empty = createEmptyTelemetry();

  const pcmSamples = payload.pcmSamples
    ? payload.pcmSamples instanceof Float32Array
      ? payload.pcmSamples
      : new Float32Array(payload.pcmSamples)
    : new Float32Array(0);

  const sampleRate = payload.sampleRate ?? DEFAULT_SAMPLE_RATE;

  let melSpectrogram: Float32Array;
  let melFrames: number;
  let melBins: number;
  let frameRmsDb: Float32Array;
  let strideFrameEnergy: Float32Array;
  let derivedEncFrames = 0;

  if (payload.melSpectrogram) {
    melSpectrogram =
      payload.melSpectrogram instanceof Float32Array
        ? payload.melSpectrogram
        : new Float32Array(payload.melSpectrogram);
    melBins = payload.melBins ?? DEFAULT_MEL_BINS;
    melFrames = payload.melFrames ?? Math.floor(melSpectrogram.length / Math.max(1, melBins));
    frameRmsDb = new Float32Array(melFrames);
    frameRmsDb.fill(-96);
    derivedEncFrames = Math.max(1, Math.ceil(melFrames / 4));
    strideFrameEnergy = new Float32Array(derivedEncFrames);
    for (let ef = 0; ef < derivedEncFrames; ef++) {
      let sum = 0;
      let count = 0;
      for (let mf = ef * 4; mf < Math.min(melFrames, ef * 4 + 4); mf++) {
        for (let b = 0; b < melBins; b++) {
          sum += melSpectrogram[mf * melBins + b] || 0;
          count++;
        }
      }
      strideFrameEnergy[ef] = count > 0 ? sum / count : 0;
    }
  } else if (pcmSamples.length > 0) {
    const computed = computeLogMelAndAcoustics(resampleTo16k(pcmSamples, sampleRate), DEFAULT_MEL_BINS);
    melSpectrogram = computed.melSpectrogram;
    melFrames = computed.melFrames;
    melBins = DEFAULT_MEL_BINS;
    frameRmsDb = computed.frameRmsDb;
    strideFrameEnergy = computed.strideFrameEnergy;
    derivedEncFrames = computed.encoderFrames;
  } else {
    melSpectrogram = new Float32Array(0);
    melFrames = 0;
    melBins = DEFAULT_MEL_BINS;
    frameRmsDb = new Float32Array(0);
    strideFrameEnergy = new Float32Array(0);
  }

  const encoderFrames = payload.encoderFrames ?? derivedEncFrames;
  const dModel = payload.dModel ?? 0;

  const subsampledFrames = payload.subsampledFrames
    ? payload.subsampledFrames instanceof Float32Array
      ? payload.subsampledFrames
      : new Float32Array(payload.subsampledFrames)
    : new Float32Array(0);

  const macaronBlocks: MacaronBlockTelemetry[] = (payload.macaronBlocks ?? []).map((b) => {
    const flatMhsa =
      b.mhsaWeights instanceof Float32Array
        ? b.mhsaWeights
        : Array.isArray(b.mhsaWeights)
          ? new Float32Array((b.mhsaWeights as number[]).flat(2))
          : new Float32Array(0);
    const convArr =
      b.conv1dActivations instanceof Float32Array
        ? b.conv1dActivations
        : new Float32Array(b.conv1dActivations);
    const signed = new Float32Array(convArr.length);
    for (let i = 0; i < convArr.length; i++) {
      signed[i] = convArr[i];
    }
    return {
      blockIndex: b.blockIndex,
      numHeads: b.numHeads ?? 1,
      mhsaWeights: flatMhsa,
      conv1dActivations: convArr,
      conv1dSignedActivations: signed,
      residualNorms: b.residualNorms,
    };
  });

  const ctcSpikes = payload.ctcSpikes
    ? payload.ctcSpikes instanceof Float32Array
      ? payload.ctcSpikes
      : new Float32Array(payload.ctcSpikes)
    : new Float32Array(0);

  const ctcBlankBaseline = payload.ctcBlankBaseline
    ? payload.ctcBlankBaseline instanceof Float32Array
      ? payload.ctcBlankBaseline
      : new Float32Array(payload.ctcBlankBaseline)
    : new Float32Array(0);

  const ctcPeakEmissions = payload.ctcPeakEmissions
    ? payload.ctcPeakEmissions instanceof Float32Array
      ? payload.ctcPeakEmissions
      : new Float32Array(payload.ctcPeakEmissions)
    : new Float32Array(0);

  const durationSec =
    payload.durationSec ??
    (pcmSamples.length > 0 ? pcmSamples.length / sampleRate : melFrames * 0.01);

  return {
    ...empty,
    pcmSamples,
    sampleRate,
    displayDurationSec: durationSec,
    bufferDurationSec: durationSec,
    melSpectrogram,
    melFrames,
    melBins,
    frameRmsDb,
    strideFrameEnergy,
    subsampledFrames,
    encoderFrames,
    dModel,
    macaronBlocks,
    ctcSpikes,
    vocabSize: payload.vocabSize ?? 0,
    ctcBlankBaseline,
    ctcPeakEmissions,
    bpeLattice: payload.bpeLattice ?? [],
    beamHypotheses: payload.beamHypotheses ?? [],
    encoderLatencyMs: payload.encoderLatencyMs ?? null,
    sourceMode: 'model-payload',
    sourceLabel,
    intentScores: payload.intentScores ?? {},
  };
}

export function formatTimecode(seconds: number): string {
  const s = Math.max(0, Number.isFinite(seconds) ? seconds : 0);
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  const whole = Math.floor(rem);
  const centis = Math.floor((rem - whole) * 100);
  return `${String(mins).padStart(2, '0')}:${String(whole).padStart(2, '0')}.${String(centis).padStart(2, '0')}`;
}
