import { INHERENT_HEAD_ORDER } from '../types/conformer';
import type { MacaronBlockTelemetry } from '../types/conformer';
import { fft } from './conformerEngine';

export const ORT_CDN_BASE = 'https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/';
export const DEFAULT_ONNX_MODEL_URL = './assets/inherent.onnx';
export const DEFAULT_ONNX_METADATA_URL = './assets/inherent.onnx.metadata.json';

const ORT_SAMPLE_RATE = 16000;
const ORT_HOP_SAMPLES = 320; // 20ms hop matching src/inherent/features/frontend.py
const ORT_WINDOW_SAMPLES = 400; // 25ms window
const ORT_FFT_SIZE = 512;
const ORT_MEL_BINS = 128;
const ORT_DEFAULT_MAX_FRAMES = 3000;
const ORT_EPSILON = 1e-8;

export type OnnxBackendProvider = 'webgpu' | 'wasm' | 'offline-dsp';
export type OnnxBackendPreference = 'auto' | 'webgpu' | 'wasm';

export interface OnnxModelMetadata {
  version: string;
  backend?: string;
  artifact_format?: string;
  training_hash?: string;
  input_tensor?: string;
  output_tensor?: string;
  head_order?: string[];
  threshold_keys_in_order?: string[];
  default_thresholds?: Record<string, number>;
  config?: {
    model?: {
      backbone?: string;
      num_heads?: number;
      mel_bins?: number;
      max_frames?: number;
    };
    export?: {
      onnx_static_frames?: number;
      dynamic_time_axis?: boolean;
      browser_padding_value?: number;
      browser_inference_window_seconds?: number;
    };
  };
}

interface OrtTensor {
  data: Float32Array | ArrayLike<number>;
  dims: number[];
}

interface OrtInferenceSession {
  inputNames: string[];
  outputNames: string[];
  run(feeds: Record<string, OrtTensor>): Promise<Record<string, OrtTensor>>;
  release?: () => Promise<void>;
}

interface OrtNamespace {
  env: {
    wasm: {
      wasmPaths: string;
    };
  };
  Tensor: new (type: string, data: Float32Array, dims: number[]) => OrtTensor;
  InferenceSession: {
    create(
      source: ArrayBuffer | Uint8Array | string,
      options?: {
        executionProviders?: string[];
        graphOptimizationLevel?: string;
      },
    ): Promise<OrtInferenceSession>;
  };
}

export interface LoadedOnnxRuntime {
  session: OrtInferenceSession;
  metadata: OnnxModelMetadata;
  provider: 'webgpu' | 'wasm';
  modelBytes: ArrayBuffer;
}

export interface OnnxLayerTelemetry {
  encoderFrames: number;
  dModel: number;
  subsampledFrames: Float32Array;
  macaronBlocks: MacaronBlockTelemetry[];
}

export interface OnnxInferenceResult {
  scores: Record<string, number>;
  thresholds: Record<string, number>;
  matchedHeads: string[];
  topMatch: {
    head: string;
    score: number;
    threshold: number;
    matched: boolean;
  };
  latencyMs: number;
  provider: 'webgpu' | 'wasm';
  layerTelemetry: OnnxLayerTelemetry | null;
}

export interface OnnxRuntimeStatus {
  phase: 'loading' | 'ready' | 'offline';
  provider: OnnxBackendProvider;
  preference: OnnxBackendPreference;
  hasWebGpu: boolean;
  modelVersion: string;
  backbone: string;
  lastLatencyMs: number | null;
  matchedHeads: string[];
  topMatch: OnnxInferenceResult['topMatch'] | null;
  thresholds: Record<string, number>;
  errorMessage: string | null;
}

const FALLBACK_THRESHOLD_KEYS = [
  'is_interesting',
  'has_add_to_list_intent',
  'has_term_search_query',
  'has_photo_query',
  'has_calendar_event',
  'has_create_doc_intent',
  'has_person_context',
  'has_event_context',
  'has_deep_research_intent',
  'has_insight_intent',
  'has_browsing_agent_intent',
  'has_calling_agent_intent',
  'has_start_timer_intent',
] as const;

export const FALLBACK_ONNX_THRESHOLDS: Record<string, number> = {
  isInteresting: 0.57,
  hasAddToListIntent: 0.55,
  hasTermSearchQuery: 0.58,
  hasPhotoQuery: 0.6,
  hasCalendarEvent: 0.6,
  hasCreateDocIntent: 0.62,
  hasPersonContext: 0.56,
  hasEventContext: 0.58,
  hasDeepResearchIntent: 0.62,
  hasInsightIntent: 0.6,
  hasBrowsingAgentIntent: 0.62,
  hasCallingAgentIntent: 0.62,
  hasStartTimerIntent: 0.58,
};

function getGlobalOrt(): OrtNamespace | null {
  const g = globalThis as unknown as { ort?: OrtNamespace };
  return g.ort ?? null;
}

export function detectWebGpuSupport(): boolean {
  return typeof navigator !== 'undefined' && 'gpu' in navigator;
}

export function resolveExecutionProviders(preference: OnnxBackendPreference = 'auto'): Array<'webgpu' | 'wasm'> {
  const hasGpu = detectWebGpuSupport();
  if (preference === 'wasm') return ['wasm'];
  if (preference === 'webgpu') return hasGpu ? ['webgpu', 'wasm'] : ['wasm'];
  return hasGpu ? ['webgpu', 'wasm'] : ['wasm'];
}

/** Load bundled inherent.onnx and metadata with WebGPU -> WASM automatic fallback */
export async function loadInherentOnnxModel(
  preference: OnnxBackendPreference = 'auto',
  cachedModelBytes?: ArrayBuffer | null,
  cachedMetadata?: OnnxModelMetadata | null,
): Promise<LoadedOnnxRuntime> {
  const ort = getGlobalOrt();
  if (!ort) {
    throw new Error('ONNX Runtime Web (ort.min.js) not loaded');
  }
  ort.env.wasm.wasmPaths = ORT_CDN_BASE;

  let metadata: OnnxModelMetadata;
  if (cachedMetadata) {
    metadata = cachedMetadata;
  } else {
    const metaResp = await fetch(DEFAULT_ONNX_METADATA_URL, { cache: 'no-cache' });
    if (!metaResp.ok) {
      throw new Error(`Metadata fetch failed (${metaResp.status})`);
    }
    metadata = (await metaResp.json()) as OnnxModelMetadata;
  }

  let modelBytes: ArrayBuffer;
  if (cachedModelBytes) {
    modelBytes = cachedModelBytes;
  } else {
    const cacheTag = encodeURIComponent(metadata.training_hash || metadata.version || 'v1');
    const modelResp = await fetch(`${DEFAULT_ONNX_MODEL_URL}?v=${cacheTag}`);
    if (!modelResp.ok) {
      throw new Error(`ONNX model fetch failed (${modelResp.status})`);
    }
    modelBytes = await modelResp.arrayBuffer();
  }

  const providers = resolveExecutionProviders(preference);
  let lastError: unknown = null;

  for (const provider of providers) {
    try {
      const session = await ort.InferenceSession.create(modelBytes.slice(0), {
        executionProviders: [provider],
        graphOptimizationLevel: 'all',
      });
      return { session, metadata, provider, modelBytes };
    } catch (err) {
      lastError = err;
    }
  }

  throw new Error(
    `ONNX Runtime Web failed across [${providers.join(', ')}]: ${
      lastError instanceof Error ? lastError.message : String(lastError)
    }`,
  );
}

let cachedOrtHann: Float32Array | null = null;
let cachedOrtMelBank: Array<{ start: number; end: number; weights: Float32Array }> | null = null;

function getOrtHann(): Float32Array {
  if (!cachedOrtHann) {
    cachedOrtHann = new Float32Array(ORT_WINDOW_SAMPLES);
    for (let i = 0; i < ORT_WINDOW_SAMPLES; i++) {
      cachedOrtHann[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (ORT_WINDOW_SAMPLES - 1));
    }
  }
  return cachedOrtHann;
}

function hzToMel(hz: number): number {
  return 2595 * Math.log10(1 + hz / 700);
}

function melToHz(mel: number): number {
  return 700 * (10 ** (mel / 2595) - 1);
}

function getOrtMelBank(numBins: number = ORT_MEL_BINS) {
  if (cachedOrtMelBank && cachedOrtMelBank.length === numBins) return cachedOrtMelBank;
  const minMel = hzToMel(20);
  const maxMel = hzToMel(ORT_SAMPLE_RATE / 2);
  const fftBins = new Int32Array(numBins + 2);
  for (let i = 0; i < numBins + 2; i++) {
    const mel = minMel + (i / (numBins + 1)) * (maxMel - minMel);
    fftBins[i] = Math.min(
      ORT_FFT_SIZE / 2,
      Math.floor(((ORT_FFT_SIZE + 1) * melToHz(mel)) / ORT_SAMPLE_RATE),
    );
  }
  const filters: Array<{ start: number; end: number; weights: Float32Array }> = [];
  for (let m = 1; m <= numBins; m++) {
    const left = fftBins[m - 1];
    const center = Math.max(fftBins[m], left + 1);
    const right = Math.max(fftBins[m + 1], center + 1);
    const weights = new Float32Array(right - left);
    for (let k = left; k < right; k++) {
      weights[k - left] = Math.max(
        0,
        k < center ? (k - left) / (center - left) : (right - k) / (right - center),
      );
    }
    filters.push({ start: left, end: right, weights });
  }
  cachedOrtMelBank = filters;
  return filters;
}

/** Build [1, targetFrames, 128] float32 mel tensor (dynamic T_mel for observable Conformer) */
function buildOnnxMelTensor(pcm16k: Float32Array, metadata: OnnxModelMetadata): OrtTensor {
  const ort = getGlobalOrt();
  if (!ort) throw new Error('ONNX Runtime Web unavailable');

  const melBins = metadata.config?.model?.mel_bins ?? ORT_MEL_BINS;
  const maxFrames = metadata.config?.model?.max_frames ?? ORT_DEFAULT_MAX_FRAMES;
  const isDynamic = Boolean(metadata.config?.export?.dynamic_time_axis);
  const rawFrames = Math.max(4, Math.ceil(pcm16k.length / ORT_HOP_SAMPLES));
  const targetFrames = isDynamic
    ? Math.min(400, Math.ceil(rawFrames / 4) * 4)
    : (metadata.config?.export?.onnx_static_frames ?? maxFrames);
  const padVal = metadata.config?.export?.browser_padding_value ?? -12.0;

  const actualFrames = Math.min(targetFrames, rawFrames);
  const data = new Float32Array(targetFrames * melBins);
  data.fill(padVal);

  const hann = getOrtHann();
  const bank = getOrtMelBank(melBins);
  const real = new Float32Array(ORT_FFT_SIZE);
  const imag = new Float32Array(ORT_FFT_SIZE);
  const spectrum = new Float32Array(ORT_FFT_SIZE / 2 + 1);

  for (let frame = 0; frame < actualFrames; frame++) {
    const offset = frame * ORT_HOP_SAMPLES;
    real.fill(0);
    imag.fill(0);
    for (let i = 0; i < ORT_WINDOW_SAMPLES; i++) {
      real[i] = (pcm16k[offset + i] || 0) * hann[i];
    }
    fft(real, imag);
    for (let k = 0; k < spectrum.length; k++) {
      spectrum[k] = (real[k] * real[k] + imag[k] * imag[k]) / ORT_FFT_SIZE;
    }
    const row = frame * melBins;
    for (let bin = 0; bin < melBins; bin++) {
      const filt = bank[bin];
      let energy = 0;
      for (let k = filt.start; k < filt.end; k++) {
        energy += spectrum[k] * filt.weights[k - filt.start];
      }
      data[row + bin] = Math.log(energy + ORT_EPSILON);
    }
  }

  return new ort.Tensor('float32', data, [1, targetFrames, melBins]);
}

export function extractHeadThresholds(metadata: OnnxModelMetadata): Record<string, number> {
  const heads = metadata.head_order ?? [...INHERENT_HEAD_ORDER];
  const keys = metadata.threshold_keys_in_order ?? [...FALLBACK_THRESHOLD_KEYS];
  const raw = metadata.default_thresholds ?? {};
  const map: Record<string, number> = {};
  heads.forEach((head, idx) => {
    const key = keys[idx];
    map[head] = typeof raw[key] === 'number' ? raw[key] : FALLBACK_ONNX_THRESHOLDS[head] ?? 0.6;
  });
  return map;
}

/** Run real ONNX Runtime Web inference over 16kHz PCM audio */
export async function runInherentOnnxInference(
  runtime: LoadedOnnxRuntime,
  pcm16k: Float32Array,
): Promise<OnnxInferenceResult> {
  const { session, metadata, provider } = runtime;
  const inputName = metadata.input_tensor || session.inputNames[0] || 'mel_spectrogram';
  const outputName = metadata.output_tensor || session.outputNames[0] || 'intent_output';
  const heads = metadata.head_order ?? [...INHERENT_HEAD_ORDER];
  const thresholds = extractHeadThresholds(metadata);

  const t0 = performance.now();
  const tensor = buildOnnxMelTensor(pcm16k, metadata);
  const outputs = await session.run({ [inputName]: tensor });
  const outTensor = outputs[outputName] ?? outputs[session.outputNames[0]];
  const latencyMs = Number(Math.max(0.1, performance.now() - t0).toFixed(1));

  const scores: Record<string, number> = {};
  const matchedHeads: string[] = [];
  let bestIntent: OnnxInferenceResult['topMatch'] | null = null;
  let bestOverall: OnnxInferenceResult['topMatch'] | null = null;

  const isObservableLogits = Boolean(metadata.config?.export?.dynamic_time_axis);
  heads.forEach((head, idx) => {
    const rawVal = Number(outTensor?.data?.[idx] ?? 0);
    const prob = isObservableLogits ? 1 / (1 + Math.exp(-rawVal)) : rawVal;
    const score = Number(Math.max(0, Math.min(1, prob)).toFixed(3));
    const threshold = thresholds[head] ?? 0.6;
    const matched = score >= threshold;
    scores[head] = score;
    if (matched) matchedHeads.push(head);
    const candidate = { head, score, threshold, matched };
    if (!bestOverall || score > bestOverall.score) {
      bestOverall = candidate;
    }
    if (idx > 0 && (!bestIntent || score > bestIntent.score)) {
      bestIntent = candidate;
    }
  });

  // Extract real intermediate Conformer layer tensors when exposed by inherent.onnx
  let layerTelemetry: OnnxLayerTelemetry | null = null;
  const subTensor = outputs['subsampled_frames'];
  const mhsaTensor = outputs['block_mhsa_weights'];
  const convTensor = outputs['block_conv1d_activations'];
  const normsTensor = outputs['block_macaron_norms'];

  if (subTensor && mhsaTensor && convTensor && normsTensor) {
    const numBlocks = mhsaTensor.dims[0] ?? 0;
    const numHeads = mhsaTensor.dims[2] ?? 1;
    const tEnc = mhsaTensor.dims[3] ?? 0;
    const dModel = subTensor.dims[2] ?? 0;

    const subData =
      subTensor.data instanceof Float32Array
        ? new Float32Array(subTensor.data)
        : Float32Array.from(subTensor.data as ArrayLike<number>);
    const mhsaAll =
      mhsaTensor.data instanceof Float32Array
        ? mhsaTensor.data
        : Float32Array.from(mhsaTensor.data as ArrayLike<number>);
    const convAll =
      convTensor.data instanceof Float32Array
        ? convTensor.data
        : Float32Array.from(convTensor.data as ArrayLike<number>);
    const normsAll =
      normsTensor.data instanceof Float32Array
        ? normsTensor.data
        : Float32Array.from(normsTensor.data as ArrayLike<number>);

    const mhsaBlockStride = numHeads * tEnc * tEnc;
    const convBlockStride = tEnc;
    const normBlockStride = tEnc * 4;
    const macaronBlocks: MacaronBlockTelemetry[] = [];

    for (let b = 0; b < numBlocks; b++) {
      const mhsaWeights = mhsaAll.slice(b * mhsaBlockStride, (b + 1) * mhsaBlockStride);
      const conv1dActivations = convAll.slice(b * convBlockStride, (b + 1) * convBlockStride);
      const frameResidualNorms = normsAll.slice(b * normBlockStride, (b + 1) * normBlockStride);

      let sumFfn1 = 0;
      let sumMhsa = 0;
      let sumConv = 0;
      let sumFfn2 = 0;
      for (let t = 0; t < tEnc; t++) {
        sumFfn1 += frameResidualNorms[t * 4] ?? 0;
        sumMhsa += frameResidualNorms[t * 4 + 1] ?? 0;
        sumConv += frameResidualNorms[t * 4 + 2] ?? 0;
        sumFfn2 += frameResidualNorms[t * 4 + 3] ?? 0;
      }
      const invT = tEnc > 0 ? 1 / tEnc : 1;

      macaronBlocks.push({
        blockIndex: b,
        numHeads,
        mhsaWeights,
        conv1dActivations,
        conv1dSignedActivations: new Float32Array(conv1dActivations),
        residualNorms: {
          ffn1: sumFfn1 * invT,
          mhsa: sumMhsa * invT,
          conv1d: sumConv * invT,
          ffn2: sumFfn2 * invT,
        },
        frameResidualNorms,
      });
    }

    layerTelemetry = {
      encoderFrames: tEnc,
      dModel,
      subsampledFrames: subData,
      macaronBlocks,
    };
  }

  const topMatch =
    (bestIntent && (bestIntent as OnnxInferenceResult['topMatch']).matched ? bestIntent : null) ??
    bestIntent ??
    bestOverall ?? {
      head: 'isInteresting',
      score: 0,
      threshold: 0.57,
      matched: false,
    };

  return {
    scores,
    thresholds,
    matchedHeads,
    topMatch,
    latencyMs,
    provider,
    layerTelemetry,
  };
}
