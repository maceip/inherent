import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  buildTelemetryFromPcm,
  createEmptyTelemetry,
  hydrateTelemetryFromPayload,
} from '../dsp/conformerEngine';
import {
  detectWebGpuSupport,
  FALLBACK_ONNX_THRESHOLDS,
  loadInherentOnnxModel,
  runInherentOnnxInference,
} from '../dsp/onnxRuntime';
import { transcribePcmWithWhisper } from '../dsp/whisperAsr';
import type {
  LoadedOnnxRuntime,
  OnnxBackendPreference,
  OnnxRuntimeStatus,
} from '../dsp/onnxRuntime';
import { INHERENT_HEAD_ORDER } from '../types/conformer';
import type {
  ConformerModelPayload,
  ConformerTelemetryData,
  DiagnosticPreset,
  InspectorTabId,
  IntentTimelinePoint,
  PlaybackRate,
  WordLatticeNode,
  ZoomLevel,
} from '../types/conformer';

export interface UseConformerInspectorOptions {
  /** Optional external telemetry payload emitted by inherent's SmallConformer hooks */
  modelPayload?: ConformerModelPayload | null;
  /** Optional initial tab */
  initialTab?: InspectorTabId;
}

function getAudioContextCtor(): typeof AudioContext | null {
  if (typeof window === 'undefined') return null;
  return (
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext ||
    null
  );
}

export function useConformerInspector(options: UseConformerInspectorOptions = {}) {
  const { modelPayload = null, initialTab = 'end-to-end' } = options;

  const emptyData = useMemo(() => createEmptyTelemetry(), []);
  const externalTelemetry = useMemo(
    () => (modelPayload ? hydrateTelemetryFromPayload(modelPayload) : null),
    [modelPayload],
  );
  const [localTelemetry, setLocalTelemetry] = useState<ConformerTelemetryData | null>(null);
  const telemetry = localTelemetry ?? externalTelemetry ?? emptyData;

  const setTelemetry = useCallback(
    (updater: ConformerTelemetryData | ((prev: ConformerTelemetryData) => ConformerTelemetryData)) => {
      setLocalTelemetry((prevLocal) => {
        const base = prevLocal ?? externalTelemetry ?? emptyData;
        return typeof updater === 'function' ? updater(base) : updater;
      });
    },
    [externalTelemetry, emptyData],
  );

  // ONNX Runtime Web (WebGPU -> WASM fallback) state
  const onnxRuntimeRef = useRef<LoadedOnnxRuntime | null>(null);
  const onnxBusyRef = useRef<boolean>(false);
  const onnxPendingPcmRef = useRef<Float32Array | null>(null);
  const [onnxPreference, setOnnxPreference] = useState<OnnxBackendPreference>('auto');
  const [onnxStatus, setOnnxStatus] = useState<OnnxRuntimeStatus>(() => ({
    phase: 'loading',
    provider: 'offline-dsp',
    preference: 'auto',
    hasWebGpu: detectWebGpuSupport(),
    modelVersion: '0.1.0-demo',
    backbone: 'loading...',
    lastLatencyMs: null,
    matchedHeads: [],
    topMatch: null,
    thresholds: FALLBACK_ONNX_THRESHOLDS,
    errorMessage: null,
  }));

  // Global navigation & view controls
  const [appMode, setAppMode] = useState<'welcome' | 'demo' | 'debug' | 'lab'>('welcome');
  const [activeTab, setActiveTab] = useState<InspectorTabId>(initialTab);
  const [activeBlockIndex, setActiveBlockIndex] = useState<number>(0);
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [isAutoDemoRunning, setIsAutoDemoRunning] = useState<boolean>(false);
  const [showDemoOnboarding, setShowDemoOnboarding] = useState<boolean>(false);
  const autoDemoTimerRef = useRef<number | null>(null);
  const autoDemoRunningRef = useRef<boolean>(false);
  autoDemoRunningRef.current = isAutoDemoRunning;

  // Transport & Playhead state
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [currentTime, setCurrentTime] = useState<number>(0);
  const [playbackRate, setPlaybackRate] = useState<PlaybackRate>(1);
  const [zoomLevel, setZoomLevel] = useState<ZoomLevel>(1);
  const [gridSnap, setGridSnap] = useState<boolean>(true);
  const [showOverlays, setShowOverlays] = useState<boolean>(true);
  const [loopEnabled, setLoopEnabled] = useState<boolean>(false);
  const [isMuted, setIsMuted] = useState<boolean>(false);

  // Tab 4 CTC & BPE interactive controls (used only when CTC/BPE telemetry JSON is loaded)
  const [hideBlankBaseline, setHideBlankBaseline] = useState<boolean>(false);
  const [beamWidth, setBeamWidth] = useState<number>(4);
  const [selectedHypothesisId, setSelectedHypothesisId] = useState<string>('');

  // Microphone recording + ASR state
  const [isMicActive, setIsMicActive] = useState<boolean>(false);
  const isMicActiveRef = useRef<boolean>(false);
  const lastMicMeterAtRef = useRef<number>(0);
  const [micInputLevel, setMicInputLevel] = useState<number>(0);
  const [statusMessage, setStatusMessage] = useState<string>('');
  const [isWhisperRunning, setIsWhisperRunning] = useState<boolean>(false);
  const [whisperStatus, setWhisperStatus] = useState<string>('');
  const speechRecRef = useRef<{ stop: () => void } | null>(null);
  const micStartTimeMsRef = useRef<number>(0);

  // Diagnostic preset captures loaded from ./presets/manifest.json
  const [presets, setPresets] = useState<DiagnosticPreset[]>([]);
  const [activePresetId, setActivePresetId] = useState<string | null>(null);
  const activePreset = useMemo(
    () => presets.find((p) => p.id === activePresetId) ?? null,
    [presets, activePresetId],
  );

  // WebAudio playback & mic refs
  const audioCtxRef = useRef<AudioContext | null>(null);
  const audioSourceRef = useRef<AudioBufferSourceNode | null>(null);
  const audioGainRef = useRef<GainNode | null>(null);
  const isMutedRef = useRef<boolean>(false);
  isMutedRef.current = isMuted;
  const playbackAnchorCtxTimeRef = useRef<number>(0);
  const playbackAnchorOffsetRef = useRef<number>(0);
  const lastStreamInferAtRef = useRef<number>(0);
  const playbackRateRef = useRef<PlaybackRate>(playbackRate);
  playbackRateRef.current = playbackRate;
  const loopEnabledRef = useRef<boolean>(loopEnabled);
  loopEnabledRef.current = loopEnabled;
  const isPlayingRef = useRef<boolean>(isPlaying);
  isPlayingRef.current = isPlaying;
  const currentTimeRef = useRef<number>(currentTime);
  currentTimeRef.current = currentTime;

  const micStreamRef = useRef<MediaStream | null>(null);
  const micCtxRef = useRef<AudioContext | null>(null);
  const micProcessorRef = useRef<ScriptProcessorNode | null>(null);
  const micChunksRef = useRef<Float32Array[]>([]);
  const micInferTimerRef = useRef<number | null>(null);
  const micSampleRateRef = useRef<number>(16000);
  const rafRef = useRef<number | null>(null);

  const telemetryRef = useRef<ConformerTelemetryData>(telemetry);
  telemetryRef.current = telemetry;

  /** Ensure a shared AudioContext exists and is resumed inside a user gesture */
  const ensureAudioContext = useCallback(async (): Promise<AudioContext | null> => {
    const AudioCtx = getAudioContextCtor();
    if (!AudioCtx) return null;
    if (!audioCtxRef.current || audioCtxRef.current.state === 'closed') {
      audioCtxRef.current = new AudioCtx();
    }
    if (audioCtxRef.current.state === 'suspended') {
      await audioCtxRef.current.resume();
    }
    return audioCtxRef.current;
  }, []);

  /** Execute real ONNX Runtime Web inference on 16kHz PCM, serialized so session.run() never collides */
  const runOnnxOnPcm = useCallback(
    async (pcm16k: Float32Array, runtimeOverride?: LoadedOnnxRuntime | null) => {
      if (pcm16k.length === 0) return;
      const runtime = runtimeOverride ?? onnxRuntimeRef.current;
      if (!runtime) return;

      if (onnxBusyRef.current) {
        onnxPendingPcmRef.current = pcm16k;
        return;
      }

      onnxBusyRef.current = true;
      let nextPcm: Float32Array | null = pcm16k;
      try {
        while (nextPcm) {
          const currentPcm = nextPcm;
          nextPcm = null;
          onnxPendingPcmRef.current = null;
          const result = await runInherentOnnxInference(runtime, currentPcm);
          const timeSec = Number((currentPcm.length / 16000).toFixed(2));
          const intentOnly = INHERENT_HEAD_ORDER.slice(1)
            .map((h) => ({ head: h, score: result.scores[h] ?? 0 }))
            .sort((a, b) => b.score - a.score);
          const top1 = intentOnly[0] ?? { head: 'isInteresting', score: 0 };
          const top2 = intentOnly[1] ?? { head: 'hasTermSearchQuery', score: 0 };
          const point: IntentTimelinePoint = {
            timeSec,
            topHead: top1.head,
            topScore: top1.score,
            runnerUpHead: top2.head,
            runnerUpScore: top2.score,
            isInteresting: result.scores['isInteresting'] ?? 0,
            matchedHeads: result.matchedHeads,
          };

          setOnnxStatus((prev) => ({
            ...prev,
            phase: 'ready',
            provider: result.provider,
            lastLatencyMs: result.latencyMs,
            matchedHeads: result.matchedHeads,
            topMatch: result.topMatch,
            thresholds: result.thresholds,
            errorMessage: null,
          }));
          setTelemetry((prev) => {
            const filtered = prev.intentTimeline.filter((p) => Math.abs(p.timeSec - timeSec) >= 0.12);
            const nextTimeline = [...filtered, point].sort((a, b) => a.timeSec - b.timeSec);
            return {
              ...prev,
              intentScores: result.scores,
              encoderLatencyMs: result.latencyMs,
              intentTimeline: nextTimeline,
              ...(result.layerTelemetry
                ? {
                    encoderFrames: result.layerTelemetry.encoderFrames,
                    dModel: result.layerTelemetry.dModel,
                    subsampledFrames: result.layerTelemetry.subsampledFrames,
                    macaronBlocks: result.layerTelemetry.macaronBlocks,
                  }
                : {}),
            };
          });
          if (onnxPendingPcmRef.current) {
            nextPcm = onnxPendingPcmRef.current;
          }
        }
      } catch (err) {
        setOnnxStatus((prev) => ({
          ...prev,
          errorMessage: err instanceof Error ? err.message : 'ONNX inference failed',
        }));
      } finally {
        onnxBusyRef.current = false;
      }
    },
    [setTelemetry],
  );

  /** Auto-load bundled inherent.onnx on mount or when backend preference changes */
  useEffect(() => {
    let cancelled = false;
    const prevBytes = onnxRuntimeRef.current?.modelBytes ?? null;
    const prevMeta = onnxRuntimeRef.current?.metadata ?? null;

    setOnnxStatus((prev) => ({
      ...prev,
      phase: 'loading',
      preference: onnxPreference,
      errorMessage: null,
    }));

    loadInherentOnnxModel(onnxPreference, prevBytes, prevMeta)
      .then(async (loaded) => {
        if (cancelled) return;
        onnxRuntimeRef.current = loaded;
        setOnnxStatus((prev) => ({
          ...prev,
          phase: 'ready',
          provider: loaded.provider,
          preference: onnxPreference,
          modelVersion: loaded.metadata.version || '0.1.0-demo',
          backbone: loaded.metadata.config?.model?.backbone || 'small_conformer',
          errorMessage: null,
        }));
      })
      .catch((err) => {
        if (cancelled) return;
        onnxRuntimeRef.current = null;
        setOnnxStatus((prev) => ({
          ...prev,
          phase: 'offline',
          provider: 'offline-dsp',
          preference: onnxPreference,
          backbone: 'onnx-unavailable',
          errorMessage: err instanceof Error ? err.message : 'ONNX unavailable',
        }));
      });

    return () => {
      cancelled = true;
    };
  }, [onnxPreference, runOnnxOnPcm]);

  const hasAudio = telemetry.pcmSamples.length > 0;

  // Auto-populate real encoder block tensors whenever the user views Model Lab / Encoder tab with audio ready
  useEffect(() => {
    if (
      activeTab === 'block-attention-conv' &&
      onnxStatus.phase === 'ready' &&
      hasAudio &&
      !isMicActive &&
      telemetry.macaronBlocks.length === 0
    ) {
      void runOnnxOnPcm(telemetryRef.current.pcmSamples);
    }
  }, [activeTab, onnxStatus.phase, hasAudio, isMicActive, telemetry.macaronBlocks.length, runOnnxOnPcm]);
  const duration = telemetry.displayDurationSec;
  const progress = duration > 0 ? Math.max(0, Math.min(1, currentTime / duration)) : 0;

  const activeEncoderFrame =
    telemetry.encoderFrames > 0
      ? Math.min(telemetry.encoderFrames - 1, Math.max(0, Math.round(progress * (telemetry.encoderFrames - 1))))
      : 0;
  const activeMelFrame =
    telemetry.melFrames > 0
      ? Math.min(telemetry.melFrames - 1, Math.max(0, Math.round(progress * (telemetry.melFrames - 1))))
      : 0;

  const activeBlock =
    telemetry.macaronBlocks.length > 0
      ? telemetry.macaronBlocks[Math.min(activeBlockIndex, telemetry.macaronBlocks.length - 1)]
      : null;

  /** Stop active WebAudio BufferSourceNode and animation loop */
  const stopAudioSource = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (audioSourceRef.current) {
      try {
        audioSourceRef.current.onended = null;
        audioSourceRef.current.stop();
        audioSourceRef.current.disconnect();
      } catch {
        // Ignore already stopped source
      }
      audioSourceRef.current = null;
    }
  }, []);

  /** Start real WebAudio playback synced to AudioContext.currentTime */
  const startPlaybackFrom = useCallback(
    async (
      offsetSec: number,
      rate: PlaybackRate,
      pcmOverride?: Float32Array,
      sampleRateOverride?: number,
    ) => {
      const pcm = pcmOverride ?? telemetryRef.current.pcmSamples;
      const sampleRate = sampleRateOverride ?? telemetryRef.current.sampleRate;
      if (pcm.length === 0) {
        setStatusMessage('No audio to play — record with Mic or upload a WAV file first');
        setIsPlaying(false);
        return;
      }

      stopAudioSource();
      const ctx = await ensureAudioContext();
      if (!ctx) {
        setStatusMessage('WebAudio is unavailable in this browser');
        setIsPlaying(false);
        return;
      }

      const clipDuration = pcm.length / sampleRate;
      const safeOffset = offsetSec >= clipDuration - 0.02 ? 0 : Math.max(0, offsetSec);

      const buf = ctx.createBuffer(1, pcm.length, sampleRate);
      buf.getChannelData(0).set(pcm);

      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.playbackRate.value = rate;
      src.loop = loopEnabledRef.current;

      const gain = ctx.createGain();
      gain.gain.value = isMutedRef.current ? 0 : 1.0;
      audioGainRef.current = gain;

      src.connect(gain);
      gain.connect(ctx.destination);

      playbackAnchorCtxTimeRef.current = ctx.currentTime;
      playbackAnchorOffsetRef.current = safeOffset;
      lastStreamInferAtRef.current = 0;
      setCurrentTime(safeOffset);
      setIsPlaying(true);

      src.onended = () => {
        if (audioSourceRef.current !== src) return;
        if (!loopEnabledRef.current) {
          stopAudioSource();
          setIsPlaying(false);
          setCurrentTime(clipDuration);
          // Final full-clip ONNX pass as playback finishes
          void runOnnxOnPcm(pcm);
        }
      };

      src.start(0, safeOffset);
      audioSourceRef.current = src;

      const tick = () => {
        if (!audioSourceRef.current || audioSourceRef.current !== src) return;
        const elapsed = (ctx.currentTime - playbackAnchorCtxTimeRef.current) * playbackRateRef.current;
        const rawPos = playbackAnchorOffsetRef.current + elapsed;
        const activePos = loopEnabledRef.current
          ? clipDuration > 0
            ? rawPos % clipDuration
            : 0
          : Math.min(clipDuration, rawPos);
        setCurrentTime(activePos);

        // Stream real ONNX inference on the heard audio prefix pcm[0..activePos] every ~280ms
        const nowMs = performance.now();
        if (nowMs - lastStreamInferAtRef.current >= 280) {
          const endSample = Math.min(pcm.length, Math.max(4000, Math.floor(activePos * sampleRate)));
          if (endSample >= 4000) {
            lastStreamInferAtRef.current = nowMs;
            void runOnnxOnPcm(pcm.subarray(0, endSample));
          }
        }

        if (!loopEnabledRef.current && rawPos >= clipDuration) {
          stopAudioSource();
          setIsPlaying(false);
          void runOnnxOnPcm(pcm);
          return;
        }
        rafRef.current = requestAnimationFrame(tick);
      };
      rafRef.current = requestAnimationFrame(tick);
    },
    [ensureAudioContext, stopAudioSource, runOnnxOnPcm],
  );

  /** Helper to merge captured mic chunks into a single PCM buffer and run DSP + ONNX */
  const mergeMicChunks = useCallback((): Float32Array | null => {
    const chunks = micChunksRef.current;
    if (chunks.length === 0) return null;
    const total = chunks.reduce((sum, c) => sum + c.length, 0);
    if (total < 400) return null;
    const merged = new Float32Array(total);
    let offset = 0;
    for (const chunk of chunks) {
      merged.set(chunk, offset);
      offset += chunk.length;
    }
    return merged;
  }, []);

  /** Finalize active microphone recording and return the captured telemetry */
  const stopMicrophoneCapture = useCallback(async (): Promise<ConformerTelemetryData | null> => {
    isMicActiveRef.current = false;
    setIsMicActive(false);
    setMicInputLevel(0);

    if (speechRecRef.current) {
      try {
        speechRecRef.current.stop();
      } catch {
        // Ignore speech recognition stop error
      }
      speechRecRef.current = null;
    }
    if (micInferTimerRef.current !== null) {
      window.clearInterval(micInferTimerRef.current);
      micInferTimerRef.current = null;
    }
    if (micProcessorRef.current) {
      try {
        micProcessorRef.current.onaudioprocess = null;
        micProcessorRef.current.disconnect();
      } catch {
        // Ignore disconnect error
      }
      micProcessorRef.current = null;
    }
    if (micStreamRef.current) {
      micStreamRef.current.getTracks().forEach((t) => t.stop());
      micStreamRef.current = null;
    }
    if (micCtxRef.current) {
      const ctxToClose = micCtxRef.current;
      micCtxRef.current = null;
      try {
        await ctxToClose.close();
      } catch {
        // Ignore close error
      }
    }

    const merged = mergeMicChunks();
    micChunksRef.current = [];
    if (!merged) {
      setStatusMessage('No microphone audio was captured — check mic input and try again');
      return null;
    }

    // Preserve captured words & last ONNX tensors until final ONNX run completes (zero UI flash)
    const prevTel = telemetryRef.current;
    const nextTelemetry = {
      ...buildTelemetryFromPcm(
        merged,
        micSampleRateRef.current,
        'microphone',
        'Microphone Recording',
      ),
      wordLattice: prevTel.wordLattice,
      intentScores: prevTel.intentScores,
      intentTimeline: prevTel.intentTimeline,
      macaronBlocks: prevTel.macaronBlocks,
      encoderLatencyMs: prevTel.encoderLatencyMs,
    };
    telemetryRef.current = nextTelemetry;
    setTelemetry(nextTelemetry);
    setActivePresetId(null);
    setCurrentTime(0);
    setStatusMessage(
      `Recorded ${nextTelemetry.bufferDurationSec.toFixed(2)}s — press Play to listen or scrub the timeline`,
    );
    void runOnnxOnPcm(nextTelemetry.pcmSamples);
    return nextTelemetry;
  }, [mergeMicChunks, setTelemetry, runOnnxOnPcm]);

  /** Toggle Play / Pause directly inside user gesture (auto-stops mic if recording) */
  const togglePlay = useCallback(async () => {
    setShowDemoOnboarding(false);
    if (isPlayingRef.current) {
      stopAudioSource();
      setIsPlaying(false);
      return;
    }

    // If user hits Play while still recording, finalize recording first and play from 00:00.00
    if (isMicActive) {
      const captured = await stopMicrophoneCapture();
      if (captured && captured.pcmSamples.length > 0) {
        await startPlaybackFrom(0, playbackRateRef.current, captured.pcmSamples, captured.sampleRate);
      }
      return;
    }

    if (telemetryRef.current.pcmSamples.length === 0) {
      setStatusMessage('No audio loaded — click Mic to record or WAV to upload');
      return;
    }

    const dur = telemetryRef.current.displayDurationSec;
    const startAt = dur > 0 && currentTimeRef.current >= dur - 0.05 ? 0 : currentTimeRef.current;
    await startPlaybackFrom(startAt, playbackRateRef.current);
  }, [isMicActive, stopMicrophoneCapture, startPlaybackFrom, stopAudioSource]);

  const stop = useCallback(() => {
    setShowDemoOnboarding(false);
    if (isMicActiveRef.current) {
      void stopMicrophoneCapture();
    }
    if (autoDemoTimerRef.current !== null) {
      window.clearTimeout(autoDemoTimerRef.current);
      autoDemoTimerRef.current = null;
    }
    setIsAutoDemoRunning(false);
    autoDemoRunningRef.current = false;
    stopAudioSource();
    setIsPlaying(false);
    setCurrentTime(0);
    // Reset scores & intent timeline back to idle so pressing Play replays live streaming inference
    setTelemetry((prev) => ({
      ...prev,
      intentScores: {},
      intentTimeline: [],
      encoderLatencyMs: null,
    }));
  }, [stopMicrophoneCapture, stopAudioSource, setTelemetry]);

  const handleSetPlaybackRate = useCallback(
    (nextRate: PlaybackRate) => {
      setPlaybackRate(nextRate);
      playbackRateRef.current = nextRate;
      if (isPlayingRef.current) {
        void startPlaybackFrom(currentTimeRef.current, nextRate);
      }
    },
    [startPlaybackFrom],
  );

  const toggleMute = useCallback(() => {
    setIsMuted((prev) => {
      const next = !prev;
      isMutedRef.current = next;
      if (audioGainRef.current) {
        audioGainRef.current.gain.value = next ? 0 : 1.0;
      }
      return next;
    });
  }, []);

  const handleSetLoopEnabled = useCallback((updater: boolean | ((prev: boolean) => boolean)) => {
    setLoopEnabled((prev) => {
      const next = typeof updater === 'function' ? updater(prev) : updater;
      loopEnabledRef.current = next;
      if (audioSourceRef.current) {
        audioSourceRef.current.loop = next;
      }
      return next;
    });
  }, []);

  const seekToProgress = useCallback(
    (nextProgress: number) => {
      const dur = telemetryRef.current.displayDurationSec;
      if (dur <= 0) return;
      const clamped = Math.max(0, Math.min(1, nextProgress));
      let snapped = clamped;
      if (gridSnap && telemetryRef.current.encoderFrames > 1) {
        const frame = Math.round(clamped * (telemetryRef.current.encoderFrames - 1));
        snapped = frame / (telemetryRef.current.encoderFrames - 1);
      }
      const nextSec = snapped * dur;
      setCurrentTime(nextSec);
      if (isPlayingRef.current) {
        void startPlaybackFrom(nextSec, playbackRateRef.current);
      } else if (nextSec >= 0.25) {
        const endSample = Math.min(
          telemetryRef.current.pcmSamples.length,
          Math.floor(nextSec * telemetryRef.current.sampleRate),
        );
        if (endSample >= 4000) {
          void runOnnxOnPcm(telemetryRef.current.pcmSamples.subarray(0, endSample));
        }
      }
    },
    [gridSnap, startPlaybackFrom, runOnnxOnPcm],
  );

  const seekToFrame = useCallback(
    (frameIndex: number) => {
      const total = telemetryRef.current.encoderFrames;
      const dur = telemetryRef.current.displayDurationSec;
      if (total <= 1 || dur <= 0) return;
      const clampedFrame = Math.max(0, Math.min(total - 1, frameIndex));
      const nextSec = (clampedFrame / (total - 1)) * dur;
      setCurrentTime(nextSec);
      if (isPlayingRef.current) {
        void startPlaybackFrom(nextSec, playbackRateRef.current);
      }
    },
    [startPlaybackFrom],
  );

  /** Step forward/backward by 10ms (1 mel frame) or 40ms (1 encoder frame) */
  const stepFrame = useCallback(
    (direction: -1 | 1, stride: '10ms' | '40ms' = '40ms') => {
      const dur = telemetryRef.current.displayDurationSec;
      if (dur <= 0) return;
      stopAudioSource();
      setIsPlaying(false);
      const stepSec = stride === '40ms' ? 0.04 : 0.01;
      const nextSec = Math.max(0, Math.min(dur, currentTimeRef.current + direction * stepSec));
      setCurrentTime(nextSec);
    },
    [stopAudioSource],
  );

  /** Clear current audio and return to empty state */
  const clearAudio = useCallback(() => {
    stopAudioSource();
    setIsPlaying(false);
    setCurrentTime(0);
    setActivePresetId(null);
    const empty = createEmptyTelemetry();
    telemetryRef.current = empty;
    setLocalTelemetry(empty);
    setStatusMessage('Cleared audio buffer');
  }, [stopAudioSource]);

  /** Load a real diagnostic preset WAV from ./presets/, run real ONNX telemetry, and park playhead */
  const loadPresetCapture = useCallback(
    async (preset: DiagnosticPreset, switchTab: boolean = true) => {
      if (isMicActive) {
        await stopMicrophoneCapture();
      }
      stopAudioSource();
      setIsPlaying(false);
      setActivePresetId(preset.id);
      if (switchTab) {
        setActiveTab(preset.defaultTab);
      }
      setStatusMessage(`Loading ${preset.shortLabel}...`);
      try {
        const resp = await fetch(preset.audioUrl);
        if (!resp.ok) {
          throw new Error(`Preset audio fetch failed (${resp.status})`);
        }
        const arrayBuf = await resp.arrayBuffer();
        const AudioCtx = getAudioContextCtor();
        if (!AudioCtx) {
          throw new Error('WebAudio decoding unavailable');
        }
        const ctx = new AudioCtx();
        const decoded = await ctx.decodeAudioData(arrayBuf);
        const mono = new Float32Array(decoded.length);
        for (let ch = 0; ch < decoded.numberOfChannels; ch++) {
          const data = decoded.getChannelData(ch);
          for (let i = 0; i < data.length; i++) {
            mono[i] += data[i] / decoded.numberOfChannels;
          }
        }
        await ctx.close();

        const nextTelemetry = buildTelemetryFromPcm(
          mono,
          decoded.sampleRate,
          'wav',
          preset.title,
        );
        telemetryRef.current = nextTelemetry;
        setTelemetry(nextTelemetry);
        setCurrentTime(0);
        setStatusMessage(`${preset.shortLabel} — press Play to run live ONNX`);
      } catch (err) {
        setStatusMessage(
          `Failed to load preset: ${err instanceof Error ? err.message : 'unknown error'}`,
        );
      }
    },
    [isMicActive, stopMicrophoneCapture, stopAudioSource, setTelemetry],
  );

  const selectPreset = useCallback(
    (presetId: string) => {
      setShowDemoOnboarding(false);
      if (!presetId) {
        clearAudio();
        return;
      }
      const target = presets.find((p) => p.id === presetId);
      if (target) {
        void loadPresetCapture(target, false);
      }
    },
    [presets, loadPresetCapture, clearAudio],
  );

  // Load ./presets/manifest.json on mount (do not auto-run inference until user starts Demo or Debug)
  const presetsLoadedRef = useRef(false);
  useEffect(() => {
    if (presetsLoadedRef.current || modelPayload) return;
    presetsLoadedRef.current = true;
    fetch('./presets/manifest.json')
      .then((res) => (res.ok ? (res.json() as Promise<DiagnosticPreset[]>) : []))
      .then((list) => {
        if (!Array.isArray(list) || list.length === 0) return;
        setPresets(list);
      })
      .catch(() => {
        // Offline or no presets bundled
      });
  }, [modelPayload]);

  const stopAutoDemo = useCallback(() => {
    if (autoDemoTimerRef.current !== null) {
      window.clearTimeout(autoDemoTimerRef.current);
      autoDemoTimerRef.current = null;
    }
    setIsAutoDemoRunning(false);
    autoDemoRunningRef.current = false;
  }, []);

  const dismissDemoOnboarding = useCallback(() => {
    setShowDemoOnboarding(false);
  }, []);

  /** Enter Demo Mode: does NOT auto-play or loop. Loads a sample muted and spotlights the Play button for one live pass. */
  const startAutomatedDemo = useCallback(async () => {
    stopAutoDemo();
    stopAudioSource();
    setIsPlaying(false);
    setLoopEnabled(false);
    loopEnabledRef.current = false;
    setIsMuted(true);
    isMutedRef.current = true;
    if (audioGainRef.current) {
      audioGainRef.current.gain.value = 0;
    }
    setAppMode((prev) => {
      if (prev === 'welcome') {
        setActiveTab('output-ctc-lattice');
      }
      return 'demo';
    });

    const list =
      presets.length > 0
        ? presets
        : await fetch('./presets/manifest.json')
            .then((r) => (r.ok ? (r.json() as Promise<DiagnosticPreset[]>) : []))
            .catch(() => []);
    if (presets.length === 0 && list.length > 0) {
      setPresets(list);
    }
    if (list.length > 0 && telemetryRef.current.pcmSamples.length === 0) {
      await loadPresetCapture(list[0], false);
    }
    setShowDemoOnboarding(true);
    setStatusMessage('Press Play to run one live ONNX pass on this view');
  }, [presets, loadPresetCapture, stopAudioSource, stopAutoDemo]);

  const enterDebugMode = useCallback(async () => {
    stopAutoDemo();
    setShowDemoOnboarding(false);
    setAppMode('debug');
    setActiveTab('end-to-end');
    setIsMuted(false);
    isMutedRef.current = false;
    if (presets.length > 0 && telemetryRef.current.pcmSamples.length === 0) {
      await loadPresetCapture(presets[0], false);
    }
  }, [stopAutoDemo, presets, loadPresetCapture]);

  const enterLabMode = useCallback(async () => {
    stopAutoDemo();
    setShowDemoOnboarding(false);
    setAppMode('lab');
    setActiveTab('block-attention-conv');
    setIsMuted(false);
    isMutedRef.current = false;

    const list =
      presets.length > 0
        ? presets
        : await fetch('./presets/manifest.json')
            .then((r) => (r.ok ? (r.json() as Promise<DiagnosticPreset[]>) : []))
            .catch(() => []);
    if (presets.length === 0 && list.length > 0) {
      setPresets(list);
    }
    if (list.length > 0 && telemetryRef.current.pcmSamples.length === 0) {
      await loadPresetCapture(list[0], false);
    }
    if (telemetryRef.current.pcmSamples.length > 0 && telemetryRef.current.macaronBlocks.length === 0) {
      await runOnnxOnPcm(telemetryRef.current.pcmSamples);
    }
  }, [stopAutoDemo, presets, loadPresetCapture, runOnnxOnPcm]);

  const returnToWelcome = useCallback(() => {
    stopAutoDemo();
    setShowDemoOnboarding(false);
    stopAudioSource();
    setIsPlaying(false);
    setAppMode('welcome');
  }, [stopAutoDemo, stopAudioSource]);

  /** Load an external WAV/audio file or Python ConformerTelemetryExtractor JSON dump */
  const loadWavFile = useCallback(
    async (file: File) => {
      if (isMicActive) {
        await stopMicrophoneCapture();
      }
      stopAudioSource();
      setIsPlaying(false);

      if (file.name.toLowerCase().endsWith('.json')) {
        try {
          const parsed = JSON.parse(await file.text()) as ConformerModelPayload;
          const hydrated = hydrateTelemetryFromPayload(parsed, file.name);
          telemetryRef.current = hydrated;
          setTelemetry(hydrated);
          setCurrentTime(0);
          setStatusMessage(`Loaded PyTorch telemetry JSON: ${file.name}`);
          if (hydrated.pcmSamples.length > 0) {
            await runOnnxOnPcm(hydrated.pcmSamples);
          }
        } catch (err) {
          setStatusMessage(
            `Invalid telemetry JSON: ${err instanceof Error ? err.message : 'parse error'}`,
          );
        }
        return;
      }

      setStatusMessage(`Decoding ${file.name}...`);
      try {
        const arrayBuf = await file.arrayBuffer();
        const AudioCtx = getAudioContextCtor();
        if (!AudioCtx) {
          setStatusMessage('WebAudio decoding is unavailable in this browser');
          return;
        }
        const ctx = new AudioCtx();
        const decoded = await ctx.decodeAudioData(arrayBuf);
        const mono = new Float32Array(decoded.length);
        for (let ch = 0; ch < decoded.numberOfChannels; ch++) {
          const data = decoded.getChannelData(ch);
          for (let i = 0; i < data.length; i++) {
            mono[i] += data[i] / decoded.numberOfChannels;
          }
        }
        await ctx.close();
        const nextTelemetry = buildTelemetryFromPcm(mono, decoded.sampleRate, 'wav', file.name);
        telemetryRef.current = nextTelemetry;
        setTelemetry(nextTelemetry);
        setActivePresetId(null);
        setCurrentTime(0);
        setStatusMessage(
          `Loaded ${file.name} (${decoded.duration.toFixed(2)}s @ ${decoded.sampleRate}Hz)`,
        );
        await runOnnxOnPcm(nextTelemetry.pcmSamples);
      } catch (err) {
        setStatusMessage(
          `Failed to decode audio: ${err instanceof Error ? err.message : 'unknown error'}`,
        );
      }
    },
    [isMicActive, stopMicrophoneCapture, stopAudioSource, setTelemetry, runOnnxOnPcm],
  );

  /** Toggle live microphone capture -> feeds real PCM into DSP + ONNX Runtime Web */
  const toggleMicrophone = useCallback(async () => {
    if (isMicActiveRef.current) {
      await stopMicrophoneCapture();
      return;
    }

    if (!navigator.mediaDevices?.getUserMedia) {
      setStatusMessage('Microphone requires HTTPS or localhost');
      return;
    }

    setShowDemoOnboarding(false);
    stopAudioSource();
    setIsPlaying(false);

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      const AudioCtx = getAudioContextCtor();
      if (!AudioCtx) {
        stream.getTracks().forEach((t) => t.stop());
        setStatusMessage('WebAudio is unavailable in this browser');
        return;
      }

      const ctx = new AudioCtx();
      if (ctx.state === 'suspended') {
        await ctx.resume();
      }

      micStreamRef.current = stream;
      micCtxRef.current = ctx;
      micSampleRateRef.current = ctx.sampleRate;
      micChunksRef.current = [];

      const source = ctx.createMediaStreamSource(stream);
      const processor = ctx.createScriptProcessor(4096, 1, 1);
      // Route through a zero-gain node to destination so onaudioprocess fires reliably with zero feedback echo
      const silentGain = ctx.createGain();
      silentGain.gain.value = 0;

      processor.onaudioprocess = (ev) => {
        if (!isMicActiveRef.current) return;
        const input = ev.inputBuffer.getChannelData(0);
        const copy = new Float32Array(input);
        micChunksRef.current.push(copy);

        // Throttle live RMS meter UI updates (~150ms) to avoid 12fps full-tree re-renders
        const nowMs = performance.now();
        if (nowMs - lastMicMeterAtRef.current >= 150) {
          lastMicMeterAtRef.current = nowMs;
          let sq = 0;
          for (let i = 0; i < copy.length; i++) {
            sq += copy[i] * copy[i];
          }
          const rms = Math.sqrt(sq / copy.length);
          setMicInputLevel(Math.min(1, rms * 5));
        }

        // Keep up to the most recent 15 seconds in memory
        const maxChunks = Math.ceil((ctx.sampleRate * 15) / 4096);
        while (micChunksRef.current.length > maxChunks) {
          micChunksRef.current.shift();
        }
      };

      source.connect(processor);
      processor.connect(silentGain);
      silentGain.connect(ctx.destination);
      micProcessorRef.current = processor;

      isMicActiveRef.current = true;
      setIsMicActive(true);
      micStartTimeMsRef.current = performance.now();
      setStatusMessage('Recording live... speak now, then click Stop (or Play) to listen back');

      // Start Web Speech API alongside mic capture to populate real Word Lattice + alternatives
      const SpeechRecCtor =
        (window as unknown as { SpeechRecognition?: new () => unknown; webkitSpeechRecognition?: new () => unknown })
          .SpeechRecognition ||
        (window as unknown as { webkitSpeechRecognition?: new () => unknown }).webkitSpeechRecognition;

      if (SpeechRecCtor) {
        try {
          const rec = new SpeechRecCtor() as {
            continuous: boolean;
            interimResults: boolean;
            maxAlternatives: number;
            lang: string;
            onresult: ((ev: { results: ArrayLike<{ length: number; [k: number]: { transcript: string; confidence: number } }> }) => void) | null;
            onerror: (() => void) | null;
            start: () => void;
            stop: () => void;
          };
          rec.continuous = true;
          rec.interimResults = true;
          rec.maxAlternatives = 3;
          rec.lang = 'en-US';
          rec.onresult = (ev) => {
            const elapsedSec = Math.max(0.2, (performance.now() - micStartTimeMsRef.current) / 1000);
            const nodes: WordLatticeNode[] = [];
            let wordIdx = 0;
            for (let r = 0; r < ev.results.length; r++) {
              const res = ev.results[r];
              const primary = res[0];
              if (!primary?.transcript) continue;
              const words = primary.transcript.trim().split(/\s+/).filter(Boolean);
              const altTexts: Array<{ words: string[]; conf: number }> = [];
              for (let a = 1; a < res.length; a++) {
                const alt = res[a];
                if (alt?.transcript) {
                  altTexts.push({
                    words: alt.transcript.trim().split(/\s+/).filter(Boolean),
                    conf: alt.confidence > 0 ? alt.confidence : 0.45,
                  });
                }
              }
              words.forEach((w, wi) => {
                const alts: Array<{ word: string; confidence: number }> = [];
                for (const at of altTexts) {
                  const candidate = at.words[wi];
                  if (candidate && candidate.toLowerCase() !== w.toLowerCase()) {
                    alts.push({ word: candidate, confidence: Number(at.conf.toFixed(2)) });
                  }
                }
                nodes.push({
                  id: `ws-${wordIdx}`,
                  word: w,
                  startSec: 0,
                  endSec: 0,
                  confidence: primary.confidence > 0 ? Number(primary.confidence.toFixed(2)) : 0.9,
                  alternatives: alts.slice(0, 2),
                  source: 'web-speech',
                });
                wordIdx++;
              });
            }
            const step = elapsedSec / Math.max(1, nodes.length);
            const timed = nodes.map((n, idx) => ({
              ...n,
              startSec: Number((idx * step).toFixed(2)),
              endSec: Number(((idx + 1) * step).toFixed(2)),
            }));
            setTelemetry((prev) => ({ ...prev, wordLattice: timed }));
          };
          rec.onerror = () => {
            // Silently ignore if offline or unsupported; ONNX audio capture still works
          };
          rec.start();
          speechRecRef.current = rec;
        } catch {
          speechRecRef.current = null;
        }
      }

      // Live spectrogram + ONNX updates every 900ms while recording (preserving existing tensors so UI never flashes)
      micInferTimerRef.current = window.setInterval(() => {
        if (!isMicActiveRef.current) return;
        const merged = mergeMicChunks();
        if (!merged) return;
        const liveTel = buildTelemetryFromPcm(
          merged,
          micSampleRateRef.current,
          'microphone',
          'Live Mic (recording...)',
        );
        const preserved: ConformerTelemetryData = {
          ...liveTel,
          intentScores: telemetryRef.current.intentScores,
          intentTimeline: telemetryRef.current.intentTimeline,
          macaronBlocks: telemetryRef.current.macaronBlocks,
          wordLattice: telemetryRef.current.wordLattice,
          encoderLatencyMs: telemetryRef.current.encoderLatencyMs,
        };
        telemetryRef.current = preserved;
        setTelemetry(preserved);
        void runOnnxOnPcm(preserved.pcmSamples);
      }, 900);
    } catch (err) {
      isMicActiveRef.current = false;
      setIsMicActive(false);
      setStatusMessage(
        err instanceof Error ? `Microphone error: ${err.message}` : 'Microphone permission denied',
      );
    }
  }, [stopMicrophoneCapture, stopAudioSource, mergeMicChunks, setTelemetry, runOnnxOnPcm]);

  /** Tab 4 interactive BPE Merge (only operates on real loaded BPE tokens) */
  const mergeBpeTokens = useCallback(() => {
    setTelemetry((prev) => {
      const idx = prev.bpeLattice.findIndex(
        (_tok, i) =>
          i < prev.bpeLattice.length - 1 &&
          !prev.bpeLattice[i + 1].token.startsWith('_'),
      );
      if (idx === -1) return prev;
      const first = prev.bpeLattice[idx];
      const second = prev.bpeLattice[idx + 1];
      const merged = {
        ...first,
        id: `${first.id}+${second.id}`,
        token: `${first.token}${second.token}`,
        endFrame: second.endFrame,
        confidence: Number(((first.confidence + second.confidence) / 2).toFixed(2)),
        originalParts: [first, second],
      };
      return {
        ...prev,
        bpeLattice: [
          ...prev.bpeLattice.slice(0, idx),
          merged,
          ...prev.bpeLattice.slice(idx + 2),
        ],
      };
    });
  }, [setTelemetry]);

  const splitBpeToken = useCallback(() => {
    setTelemetry((prev) => {
      const idx = prev.bpeLattice.findIndex(
        (tok) => tok.originalParts && tok.originalParts.length > 1,
      );
      if (idx === -1) return prev;
      const parts = prev.bpeLattice[idx].originalParts!;
      return {
        ...prev,
        bpeLattice: [
          ...prev.bpeLattice.slice(0, idx),
          ...parts,
          ...prev.bpeLattice.slice(idx + 1),
        ],
      };
    });
  }, [setTelemetry]);

  /** Run real in-browser Whisper Tiny ONNX ASR on the current audio buffer */
  const runWhisperTranscription = useCallback(async () => {
    const pcm = telemetryRef.current.pcmSamples;
    const dur = telemetryRef.current.bufferDurationSec;
    if (pcm.length === 0 || isWhisperRunning) return;
    setIsWhisperRunning(true);
    setWhisperStatus('Initializing Whisper ONNX...');
    try {
      const words = await transcribePcmWithWhisper(pcm, dur, (msg) => setWhisperStatus(msg));
      setTelemetry((prev) => ({ ...prev, wordLattice: words }));
      setWhisperStatus(
        words.length > 0 ? `Transcribed ${words.length} words via Whisper ONNX` : 'No speech detected',
      );
    } catch (err) {
      setWhisperStatus(
        `Whisper ASR error: ${err instanceof Error ? err.message : 'failed to load model'}`,
      );
    } finally {
      setIsWhisperRunning(false);
    }
  }, [isWhisperRunning, setTelemetry]);

  const cycleBeamWidth = useCallback(() => {
    setBeamWidth((prev) => (prev === 1 ? 4 : prev === 4 ? 8 : 1));
  }, []);

  const cycleZoomLevel = useCallback(() => {
    setZoomLevel((prev) => (prev === 1 ? 1.1 : prev === 1.1 ? 2 : 1));
  }, []);

  /** Encode active 16kHz mono PCM as a real 16-bit RIFF WAV file and trigger download */
  const exportAudioWav = useCallback(() => {
    const pcm = telemetryRef.current.pcmSamples;
    const sr = telemetryRef.current.sampleRate || 16000;
    if (pcm.length === 0) {
      setStatusMessage('No audio to export');
      return;
    }
    const dataBytes = pcm.length * 2;
    const buf = new ArrayBuffer(44 + dataBytes);
    const view = new DataView(buf);
    const writeStr = (off: number, s: string) => {
      for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
    };
    writeStr(0, 'RIFF');
    view.setUint32(4, 36 + dataBytes, true);
    writeStr(8, 'WAVE');
    writeStr(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, 1, true); // mono
    view.setUint32(24, sr, true);
    view.setUint32(28, sr * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, 'data');
    view.setUint32(40, dataBytes, true);
    let offset = 44;
    for (let i = 0; i < pcm.length; i++) {
      const s = Math.max(-1, Math.min(1, pcm[i]));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      offset += 2;
    }
    const blob = new Blob([buf], { type: 'audio/wav' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `inherent-audio-${Date.now()}.wav`;
    a.click();
    URL.revokeObjectURL(url);
    setStatusMessage('Exported 16kHz WAV file');
  }, []);

  /** Export real active audio/ONNX telemetry as JSON */
  const exportTelemetryJson = useCallback(() => {
    if (telemetry.sourceMode === 'empty') {
      setStatusMessage('Nothing to export — record or upload audio first');
      return;
    }
    const payload = {
      exportedAt: new Date().toISOString(),
      repository: 'maceip/inherent',
      sourceMode: telemetry.sourceMode,
      sourceLabel: telemetry.sourceLabel,
      durationSec: telemetry.bufferDurationSec,
      sampleRate: telemetry.sampleRate,
      onnxProvider: onnxStatus.provider,
      onnxModelVersion: onnxStatus.modelVersion,
      activeTab,
      activeMelFrame,
      activeEncoderFrame,
      activeFrameRmsDb: telemetry.frameRmsDb[activeMelFrame] ?? null,
      encoderLatencyMs: telemetry.encoderLatencyMs,
      intentScores: telemetry.intentScores,
      bpeLattice: telemetry.bpeLattice.map(({ originalParts: _omit, ...rest }) => rest),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `inherent-telemetry-frame-${activeMelFrame}.json`;
    a.click();
    URL.revokeObjectURL(url);
    setStatusMessage(`Exported telemetry JSON for Mel Frame ${activeMelFrame}`);
  }, [telemetry, onnxStatus.provider, onnxStatus.modelVersion, activeTab, activeMelFrame, activeEncoderFrame]);

  // Cleanup audio & mic on unmount
  useEffect(() => {
    return () => {
      stopAudioSource();
      if (speechRecRef.current) {
      try {
        speechRecRef.current.stop();
      } catch {
        // Ignore speech recognition stop error
      }
      speechRecRef.current = null;
    }
    if (micInferTimerRef.current !== null) {
        window.clearInterval(micInferTimerRef.current);
      }
      if (micStreamRef.current) {
        micStreamRef.current.getTracks().forEach((t) => t.stop());
      }
      if (micCtxRef.current) {
        void micCtxRef.current.close();
      }
      if (audioCtxRef.current) {
        void audioCtxRef.current.close();
      }
    };
  }, [stopAudioSource]);

  // Global keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement ||
        e.target instanceof HTMLSelectElement
      ) {
        return;
      }
      if (e.code === 'Space') {
        e.preventDefault();
        void togglePlay();
      } else if (e.code === 'ArrowRight') {
        e.preventDefault();
        stepFrame(1, e.shiftKey ? '10ms' : '40ms');
      } else if (e.code === 'ArrowLeft') {
        e.preventDefault();
        stepFrame(-1, e.shiftKey ? '10ms' : '40ms');
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [togglePlay, stepFrame]);

  return {
    pcmSamples: telemetry.pcmSamples,
    melSpectrogram: telemetry.melSpectrogram,
    subsampledFrames: telemetry.subsampledFrames,
    macaronBlocks: telemetry.macaronBlocks,
    ctcSpikes: telemetry.ctcSpikes,
    bpeLattice: telemetry.bpeLattice,
    telemetry,
    hasAudio,
    onnxStatus,
    onnxPreference,
    setOnnxPreference,
    activeBlock,
    appMode,
    isAutoDemoRunning,
    showDemoOnboarding,
    dismissDemoOnboarding,
    startAutomatedDemo,
    stopAutoDemo,
    enterDebugMode,
    enterLabMode,
    returnToWelcome,
    activeTab,
    setActiveTab,
    activeBlockIndex,
    setActiveBlockIndex,
    searchQuery,
    setSearchQuery,
    isPlaying,
    currentTime,
    duration,
    progress,
    activeEncoderFrame,
    activeMelFrame,
    playbackRate,
    setPlaybackRate: handleSetPlaybackRate,
    zoomLevel,
    setZoomLevel,
    cycleZoomLevel,
    gridSnap,
    setGridSnap,
    showOverlays,
    setShowOverlays,
    loopEnabled,
    setLoopEnabled: handleSetLoopEnabled,
    isMuted,
    toggleMute,
    hideBlankBaseline,
    toggleHideBlank: () => setHideBlankBaseline((v) => !v),
    beamWidth,
    cycleBeamWidth,
    selectedHypothesisId,
    setSelectedHypothesisId,
    mergeBpeTokens,
    splitBpeToken,
    togglePlay,
    stop,
    seekToProgress,
    seekToFrame,
    stepFrame,
    loadWavFile,
    clearAudio,
    presets,
    activePreset,
    activePresetId,
    selectPreset,
    toggleMicrophone,
    isMicActive,
    micInputLevel,
    runWhisperTranscription,
    isWhisperRunning,
    whisperStatus,
    statusMessage,
    exportAudioWav,
    exportTelemetryJson,
  };
}

export type ConformerInspectorController = ReturnType<typeof useConformerInspector>;
