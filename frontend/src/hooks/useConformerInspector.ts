import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  buildTelemetryFromPcm,
  DEFAULT_INITIAL_TIME_SEC,
  extractFrameWeightMatrix,
  generateDeterministicTelemetry,
  hydrateTelemetryFromPayload,
} from '../dsp/conformerEngine';
import type {
  ConformerModelPayload,
  ConformerTelemetryData,
  InspectorTabId,
  PlaybackRate,
  ZoomLevel,
} from '../types/conformer';

export interface UseConformerInspectorOptions {
  /** Optional external telemetry payload emitted by inherent's SmallConformer hooks */
  modelPayload?: ConformerModelPayload | null;
  /** Optional initial tab */
  initialTab?: InspectorTabId;
}

export function useConformerInspector(options: UseConformerInspectorOptions = {}) {
  const { modelPayload = null, initialTab = 'end-to-end' } = options;

  const fallbackData = useMemo(() => generateDeterministicTelemetry(), []);
  const externalTelemetry = useMemo(
    () => (modelPayload ? hydrateTelemetryFromPayload(modelPayload, fallbackData) : null),
    [modelPayload, fallbackData],
  );
  const [localTelemetry, setLocalTelemetry] = useState<ConformerTelemetryData | null>(null);
  const telemetry = localTelemetry ?? externalTelemetry ?? fallbackData;
  const setTelemetry = useCallback(
    (updater: ConformerTelemetryData | ((prev: ConformerTelemetryData) => ConformerTelemetryData)) => {
      setLocalTelemetry((prevLocal) => {
        const base = prevLocal ?? externalTelemetry ?? fallbackData;
        return typeof updater === 'function' ? updater(base) : updater;
      });
    },
    [externalTelemetry, fallbackData],
  );

  // Global navigation & view controls
  const [activeTab, setActiveTab] = useState<InspectorTabId>(initialTab);
  const [activeBlockIndex, setActiveBlockIndex] = useState<number>(7); // Block 08 default (Ref Image 3)
  const [searchQuery, setSearchQuery] = useState<string>('');

  // Transport & Playhead state (60fps synchronized)
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [currentTime, setCurrentTime] = useState<number>(DEFAULT_INITIAL_TIME_SEC);
  const [playbackRate, setPlaybackRate] = useState<PlaybackRate>(1);
  const [zoomLevel, setZoomLevel] = useState<ZoomLevel>(1);
  const [gridSnap, setGridSnap] = useState<boolean>(true);
  const [showOverlays, setShowOverlays] = useState<boolean>(true);
  const [loopEnabled, setLoopEnabled] = useState<boolean>(true);

  // Tab 4 CTC & BPE interactive controls
  const [hideBlankBaseline, setHideBlankBaseline] = useState<boolean>(false);
  const [beamWidth, setBeamWidth] = useState<number>(4);
  const [selectedHypothesisId, setSelectedHypothesisId] = useState<string>('hyp-5');

  // Microphone recording state
  const [isMicActive, setIsMicActive] = useState<boolean>(false);
  const [statusMessage, setStatusMessage] = useState<string>('');

  // WebAudio playback refs
  const audioCtxRef = useRef<AudioContext | null>(null);
  const audioSourceRef = useRef<AudioBufferSourceNode | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  const micChunksRef = useRef<Float32Array[]>([]);
  const rafRef = useRef<number | null>(null);
  const lastFrameTsRef = useRef<number | null>(null);

  const duration = telemetry.displayDurationSec;
  const progress = duration > 0 ? Math.max(0, Math.min(1, currentTime / duration)) : 0;

  const activeEncoderFrame = Math.min(
    telemetry.encoderFrames - 1,
    Math.max(0, Math.round(progress * (telemetry.encoderFrames - 1))),
  );
  const activeMelFrame = Math.min(
    telemetry.melFrames - 1,
    Math.max(0, Math.round(progress * (telemetry.melFrames - 1))),
  );

  const activeBlock = telemetry.macaronBlocks[activeBlockIndex] ?? telemetry.macaronBlocks[0];

  // Live 8x8 matrix (Tab 1) and 8x10 Conv2D kernel matrix (Tab 2) derived from active frame
  const liveWeightMatrix8x8 = useMemo(
    () => extractFrameWeightMatrix(telemetry, activeEncoderFrame, activeBlockIndex, 8, 8),
    [telemetry, activeEncoderFrame, activeBlockIndex],
  );

  const conv2dKernelMatrix8x10 = useMemo(
    () => extractFrameWeightMatrix(telemetry, activeEncoderFrame, activeBlockIndex, 10, 8),
    [telemetry, activeEncoderFrame, activeBlockIndex],
  );

  // Stop active WebAudio source safely
  const stopAudioSource = useCallback(() => {
    if (audioSourceRef.current) {
      try {
        audioSourceRef.current.stop();
        audioSourceRef.current.disconnect();
      } catch {
        // Ignore already stopped source
      }
      audioSourceRef.current = null;
    }
  }, []);

  // Start WebAudio buffer playback from current progress
  const startAudioPlayback = useCallback(
    (startProgress: number, rate: PlaybackRate) => {
      stopAudioSource();
      try {
        const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
        if (!AudioCtx) return;
        if (!audioCtxRef.current) {
          audioCtxRef.current = new AudioCtx();
        }
        const ctx = audioCtxRef.current;
        if (ctx.state === 'suspended') {
          void ctx.resume();
        }
        const buf = ctx.createBuffer(1, telemetry.pcmSamples.length, telemetry.sampleRate);
        buf.getChannelData(0).set(telemetry.pcmSamples);
        const src = ctx.createBufferSource();
        src.buffer = buf;
        src.playbackRate.value = rate;
        src.loop = loopEnabled;
        const gain = ctx.createGain();
        gain.gain.value = 0.28;
        src.connect(gain);
        gain.connect(ctx.destination);
        const offsetSec = (startProgress * telemetry.bufferDurationSec) % telemetry.bufferDurationSec;
        src.start(0, Math.max(0, offsetSec));
        audioSourceRef.current = src;
      } catch {
        // Headless/restricted browsers still advance the 60fps visual scrubber cleanly
      }
    },
    [telemetry.pcmSamples, telemetry.sampleRate, telemetry.bufferDurationSec, loopEnabled, stopAudioSource],
  );

  // 60fps playhead animation loop
  useEffect(() => {
    if (!isPlaying) {
      lastFrameTsRef.current = null;
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      stopAudioSource();
      return;
    }

    startAudioPlayback(progress, playbackRate);

    // Visual scrub rate scales smoothly so 5s acoustic buffer sweeps cleanly over the timeline
    const timeScale = telemetry.displayDurationSec / telemetry.bufferDurationSec;

    const tick = (ts: number) => {
      if (lastFrameTsRef.current === null) {
        lastFrameTsRef.current = ts;
      }
      const dtSec = Math.min(0.1, (ts - lastFrameTsRef.current) / 1000);
      lastFrameTsRef.current = ts;

      setCurrentTime((prev) => {
        const next = prev + dtSec * playbackRate * (telemetry.sourceMode === 'deterministic' ? timeScale * 0.25 : 1);
        if (next >= duration) {
          if (loopEnabled) return next % duration;
          setIsPlaying(false);
          return duration;
        }
        return next;
      });

      rafRef.current = requestAnimationFrame(tick);
    };

    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isPlaying, playbackRate, duration, loopEnabled, telemetry.sourceMode]);

  const togglePlay = useCallback(() => {
    setIsPlaying((prev) => !prev);
  }, []);

  const stop = useCallback(() => {
    setIsPlaying(false);
    stopAudioSource();
    setCurrentTime(0);
  }, [stopAudioSource]);

  const seekToProgress = useCallback(
    (nextProgress: number) => {
      const clamped = Math.max(0, Math.min(1, nextProgress));
      let snapped = clamped;
      if (gridSnap) {
        const frame = Math.round(clamped * (telemetry.encoderFrames - 1));
        snapped = frame / Math.max(1, telemetry.encoderFrames - 1);
      }
      setCurrentTime(snapped * duration);
      if (isPlaying) {
        startAudioPlayback(snapped, playbackRate);
      }
    },
    [duration, gridSnap, telemetry.encoderFrames, isPlaying, playbackRate, startAudioPlayback],
  );

  const seekToFrame = useCallback(
    (frameIndex: number) => {
      const clampedFrame = Math.max(0, Math.min(telemetry.encoderFrames - 1, frameIndex));
      const p = clampedFrame / Math.max(1, telemetry.encoderFrames - 1);
      setCurrentTime(p * duration);
    },
    [duration, telemetry.encoderFrames],
  );

  /** Step forward/backward by 10ms (1 mel frame) or 40ms (1 encoder frame) */
  const stepFrame = useCallback(
    (direction: -1 | 1, stride: '10ms' | '40ms' = '40ms') => {
      setIsPlaying(false);
      const totalSteps = stride === '40ms' ? telemetry.encoderFrames - 1 : telemetry.melFrames - 1;
      const stepFraction = 1 / Math.max(1, totalSteps);
      const nextProgress = Math.max(0, Math.min(1, progress + direction * stepFraction));
      setCurrentTime(nextProgress * duration);
    },
    [progress, duration, telemetry.encoderFrames, telemetry.melFrames],
  );

  /** Load an external WAV/audio file through WebAudio decodeAudioData -> Conformer DSP pipeline */
  const loadWavFile = useCallback(async (file: File) => {
    setIsPlaying(false);
    setStatusMessage(`Decoding ${file.name}...`);
    try {
      const arrayBuf = await file.arrayBuffer();
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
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
      setTelemetry(nextTelemetry);
      setCurrentTime(nextTelemetry.displayDurationSec * 0.42);
      setStatusMessage(`Loaded ${file.name} (${decoded.duration.toFixed(2)}s @ ${decoded.sampleRate}Hz)`);
    } catch (err) {
      setStatusMessage(`Failed to decode audio: ${err instanceof Error ? err.message : 'unknown error'}`);
    }
  }, [setTelemetry]);

  /** Toggle live microphone capture -> feeds real PCM into the Conformer Inspector */
  const toggleMicrophone = useCallback(async () => {
    if (isMicActive) {
      if (micStreamRef.current) {
        micStreamRef.current.getTracks().forEach((t) => t.stop());
        micStreamRef.current = null;
      }
      setIsMicActive(false);
      const chunks = micChunksRef.current;
      if (chunks.length > 0) {
        const total = chunks.reduce((sum, c) => sum + c.length, 0);
        const merged = new Float32Array(total);
        let offset = 0;
        for (const chunk of chunks) {
          merged.set(chunk, offset);
          offset += chunk.length;
        }
        const nextTelemetry = buildTelemetryFromPcm(merged, 16000, 'microphone', 'Live Microphone Capture');
        setTelemetry(nextTelemetry);
        setCurrentTime(nextTelemetry.displayDurationSec * 0.5);
        setStatusMessage(`Captured ${(merged.length / 16000).toFixed(2)}s from microphone`);
      }
      micChunksRef.current = [];
      return;
    }

    if (!navigator.mediaDevices?.getUserMedia) {
      setStatusMessage('Microphone unavailable in this browser context');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      micStreamRef.current = stream;
      micChunksRef.current = [];
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtx({ sampleRate: 16000 });
      const source = ctx.createMediaStreamSource(stream);
      const processor = ctx.createScriptProcessor(2048, 1, 1);
      processor.onaudioprocess = (ev) => {
        const input = ev.inputBuffer.getChannelData(0);
        micChunksRef.current.push(new Float32Array(input));
      };
      source.connect(processor);
      processor.connect(ctx.destination);
      setIsMicActive(true);
      setStatusMessage('Recording live microphone... click again to inspect tensors');
    } catch {
      setStatusMessage('Microphone permission denied');
    }
  }, [isMicActive, setTelemetry]);

  /** Tab 4 interactive BPE Merge: merges adjacent subword tokens like _orig + inal -> _original */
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
      const nextLattice = [
        ...prev.bpeLattice.slice(0, idx),
        merged,
        ...prev.bpeLattice.slice(idx + 2),
      ];
      return { ...prev, bpeLattice: nextLattice };
    });
  }, [setTelemetry]);

  /** Tab 4 interactive BPE Split: splits a merged token back into its BPE pieces */
  const splitBpeToken = useCallback(() => {
    setTelemetry((prev) => {
      const idx = prev.bpeLattice.findIndex((tok) => tok.originalParts && tok.originalParts.length > 1);
      if (idx === -1) return prev;
      const target = prev.bpeLattice[idx];
      const parts = target.originalParts!;
      const nextLattice = [
        ...prev.bpeLattice.slice(0, idx),
        ...parts,
        ...prev.bpeLattice.slice(idx + 1),
      ];
      return { ...prev, bpeLattice: nextLattice };
    });
  }, [setTelemetry]);

  const cycleBeamWidth = useCallback(() => {
    setBeamWidth((prev) => (prev === 1 ? 4 : prev === 4 ? 8 : 1));
  }, []);

  const cycleZoomLevel = useCallback(() => {
    setZoomLevel((prev) => (prev === 1 ? 1.1 : prev === 1.1 ? 2 : 1));
  }, []);

  /** Export current frame tensors & CTC lattice as JSON */
  const exportTelemetryJson = useCallback(() => {
    const payload = {
      exportedAt: new Date().toISOString(),
      repository: 'maceip/inherent',
      sourceMode: telemetry.sourceMode,
      sourceLabel: telemetry.sourceLabel,
      activeTab,
      activeBlock: `Block ${String(activeBlockIndex + 1).padStart(2, '0')}`,
      activeEncoderFrame,
      activeMelFrame,
      encoderShape: [1, telemetry.encoderFrames, telemetry.dModel],
      encoderLatencyMs: telemetry.encoderLatencyMs,
      residualNorms: activeBlock.residualNorms,
      liveWeightMatrix8x8,
      conv2dKernelMatrix8x10,
      bpeLattice: telemetry.bpeLattice.map(({ originalParts: _omit, ...rest }) => rest),
      intentScores: telemetry.intentScores,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `inherent-conformer-frame-${activeEncoderFrame}-block-${String(activeBlockIndex + 1).padStart(2, '0')}.json`;
    a.click();
    URL.revokeObjectURL(url);
    setStatusMessage(`Exported telemetry JSON for Frame ${activeEncoderFrame}`);
  }, [
    telemetry,
    activeTab,
    activeBlockIndex,
    activeEncoderFrame,
    activeMelFrame,
    activeBlock,
    liveWeightMatrix8x8,
    conv2dKernelMatrix8x10,
  ]);

  // Global keyboard shortcuts (Space = Play/Pause, Left/Right = step 40ms, Shift+Arrow = step 10ms)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLSelectElement) {
        return;
      }
      if (e.code === 'Space') {
        e.preventDefault();
        togglePlay();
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
    // Core Conformer tensor buffers requested by spec
    pcmSamples: telemetry.pcmSamples,
    melSpectrogram: telemetry.melSpectrogram,
    subsampledFrames: telemetry.subsampledFrames,
    macaronBlocks: telemetry.macaronBlocks,
    ctcSpikes: telemetry.ctcSpikes,
    bpeLattice: telemetry.bpeLattice,
    // Complete structured telemetry
    telemetry,
    activeBlock,
    liveWeightMatrix8x8,
    conv2dKernelMatrix8x10,
    // Playhead & transport state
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
    setPlaybackRate,
    zoomLevel,
    setZoomLevel,
    cycleZoomLevel,
    gridSnap,
    setGridSnap,
    showOverlays,
    setShowOverlays,
    loopEnabled,
    setLoopEnabled,
    // Tab 4 CTC/BPE controls
    hideBlankBaseline,
    toggleHideBlank: () => setHideBlankBaseline((v) => !v),
    beamWidth,
    cycleBeamWidth,
    selectedHypothesisId,
    setSelectedHypothesisId,
    mergeBpeTokens,
    splitBpeToken,
    // Actions
    togglePlay,
    stop,
    seekToProgress,
    seekToFrame,
    stepFrame,
    loadWavFile,
    toggleMicrophone,
    isMicActive,
    statusMessage,
    exportTelemetryJson,
  };
}

export type ConformerInspectorController = ReturnType<typeof useConformerInspector>;
