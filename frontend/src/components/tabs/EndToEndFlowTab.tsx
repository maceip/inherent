import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Mic, Upload } from 'lucide-react';
import type { ConformerInspectorController } from '../../hooks/useConformerInspector';
import { INHERENT_HEAD_ORDER } from '../../types/conformer';
import { HelpTooltip } from '../HelpTooltip';
import { PlayheadScrubber } from '../PlayheadScrubber';

interface EndToEndFlowTabProps {
  inspector: ConformerInspectorController;
}

function thermalSpectrogramRgb(v: number): [number, number, number] {
  if (v < 0.22) {
    const t = v / 0.22;
    return [Math.round(30 + t * 35), Math.round(27 + t * 30), Math.round(85 + t * 88)];
  }
  if (v < 0.5) {
    const t = (v - 0.22) / 0.28;
    return [Math.round(65 - t * 48), Math.round(57 + t * 115), Math.round(173 - t * 28)];
  }
  if (v < 0.78) {
    const t = (v - 0.5) / 0.28;
    return [Math.round(17 + t * 228), Math.round(172 + t * 12), Math.round(145 - t * 125)];
  }
  const t = (v - 0.78) / 0.22;
  return [Math.round(245 + t * 6), Math.round(184 - t * 82), Math.round(20 + t * 38)];
}

function compactHeadName(head: string): string {
  if (head === 'isInteresting') return 'isInteresting (gate)';
  return head.replace(/^has/, '').replace(/Intent$/, '');
}

export const EndToEndFlowTab: React.FC<EndToEndFlowTabProps> = ({ inspector }) => {
  const {
    hasAudio,
    pcmSamples,
    melSpectrogram,
    telemetry,
    onnxStatus,
    activeBlock,
    activeBlockIndex,
    activeEncoderFrame,
    activeMelFrame,
    progress,
    seekToProgress,
    seekToFrame,
    showOverlays,
    zoomLevel,
    setActiveTab,
    toggleMicrophone,
    isMicActive,
    loadWavFile,
  } = inspector;

  const waveCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const melCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const quickFileInputRef = useRef<HTMLInputElement | null>(null);
  const [hoveredArc, setHoveredArc] = useState<{ targetFrame: number; weight: number; head: number } | null>(null);

  // Draw Lane 1: Real 16kHz PCM Waveform
  useEffect(() => {
    const canvas = waveCanvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 860;
    const height = canvas.clientHeight || 110;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);

    ctx.fillStyle = '#CBD5E1';
    for (let x = 8; x < width; x += 12) {
      for (let y = 8; y < height; y += 12) {
        ctx.fillRect(x, y, 1.3, 1.3);
      }
    }

    const midY = height / 2;
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(width, midY);
    ctx.stroke();

    if (pcmSamples.length === 0) return;

    const barStep = 4;
    const barW = 2.6;
    const numBars = Math.floor(width / barStep);
    const visibleSamples = Math.max(1, Math.floor(pcmSamples.length / zoomLevel));
    const samplesPerBar = Math.max(1, Math.floor(visibleSamples / numBars));

    for (let i = 0; i < numBars; i++) {
      const start = i * samplesPerBar;
      let peak = 0;
      const step = Math.max(1, Math.floor(samplesPerBar / 64));
      for (let s = 0; s < samplesPerBar && start + s < pcmSamples.length; s += step) {
        const val = Math.abs(pcmSamples[start + s] || 0);
        if (val > peak) peak = val;
      }
      const quantAmp = Math.max(1, Math.round((peak * (height * 0.46)) / 2) * 2);
      const x = i * barStep + 0.5;
      const isNearPlayhead = Math.abs(i / numBars - progress) < 0.025;

      ctx.fillStyle = isNearPlayhead ? '#059669' : '#10B981';
      ctx.fillRect(x, midY - quantAmp, barW, quantAmp * 2);

      const coreH = Math.max(1, Math.round(quantAmp * 0.52));
      ctx.fillStyle = '#34D399';
      ctx.fillRect(x, midY - coreH, barW, coreH * 2);
    }
  }, [pcmSamples, zoomLevel, progress]);

  // Draw Lane 2: Real 80-Bin Log-Mel Spectrogram
  useEffect(() => {
    const canvas = melCanvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 860;
    const height = canvas.clientHeight || 124;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.scale(dpr, dpr);
    ctx.fillStyle = '#F8FAFC';
    ctx.fillRect(0, 0, width, height);

    const melFrames = telemetry.melFrames;
    const melBins = telemetry.melBins;
    if (melFrames === 0 || melSpectrogram.length === 0) return;

    const numSlices = 14;
    const sliceGap = 4;
    const sliceWidth = (width - sliceGap * (numSlices - 1)) / numSlices;
    const colsPerSlice = 10;
    const rowSteps = 20;
    const cellH = height / rowSteps;

    for (let s = 0; s < numSlices; s++) {
      const sx = s * (sliceWidth + sliceGap);
      const cellW = sliceWidth / colsPerSlice;

      for (let c = 0; c < colsPerSlice; c++) {
        const normX = (s * colsPerSlice + c) / (numSlices * colsPerSlice);
        const fIdx = Math.min(melFrames - 1, Math.floor((normX / zoomLevel) * melFrames));

        for (let r = 0; r < rowSteps; r++) {
          const bStart = (rowSteps - 1 - r) * 4;
          let sum = 0;
          for (let b = 0; b < 4; b++) {
            sum += melSpectrogram[fIdx * melBins + bStart + b] || 0;
          }
          const avg = sum / 4;
          const [R, G, B] = thermalSpectrogramRgb(avg);
          ctx.fillStyle = `rgb(${R},${G},${B})`;
          ctx.fillRect(
            sx + c * cellW,
            r * cellH,
            Math.max(1, cellW - 0.5),
            Math.max(1, cellH - 0.5),
          );
        }
      }

      ctx.strokeStyle = 'rgba(15, 23, 42, 0.14)';
      ctx.lineWidth = 1;
      ctx.strokeRect(sx + 0.5, 0.5, sliceWidth - 1, height - 1);
    }
  }, [melSpectrogram, telemetry.melFrames, telemetry.melBins, zoomLevel]);

  // Real attention arcs ONLY when an uploaded PyTorch telemetry JSON provides macaronBlocks
  const attentionArcs = useMemo(() => {
    if (!activeBlock || telemetry.encoderFrames <= 1 || activeBlock.mhsaWeights.length === 0) {
      return [];
    }
    const T = telemetry.encoderFrames;
    const H = activeBlock.numHeads;
    const arcs: Array<{ targetFrame: number; weight: number; head: number }> = [];

    for (let k = 0; k < T; k += 2) {
      if (Math.abs(k - activeEncoderFrame) < 3) continue;
      let maxW = 0;
      let bestH = 0;
      for (let h = 0; h < H; h++) {
        const w = activeBlock.mhsaWeights[h * T * T + activeEncoderFrame * T + k] || 0;
        if (w > maxW) {
          maxW = w;
          bestH = h;
        }
      }
      if (maxW > 0) {
        arcs.push({ targetFrame: k, weight: maxW, head: bestH });
      }
    }

    arcs.sort((a, b) => b.weight - a.weight);
    return arcs.slice(0, 12);
  }, [activeBlock, activeEncoderFrame, telemetry.encoderFrames]);

  // Compact top-5 ranked heads so the Overview card fits cleanly above the fold
  const topRankedHeads = useMemo(() => {
    const scores = telemetry.intentScores;
    return [...INHERENT_HEAD_ORDER]
      .sort((a, b) => (scores[b] ?? 0) - (scores[a] ?? 0))
      .slice(0, 6);
  }, [telemetry.intentScores]);

  const activeRmsDb = telemetry.frameRmsDb[activeMelFrame];
  const hasIntentScores = Object.keys(telemetry.intentScores).length > 0;

  return (
    <div className="workspace-stage light-studio end-to-end-stage">
      <input
        ref={quickFileInputRef}
        type="file"
        accept="audio/wav,audio/*,.json,application/json"
        className="sr-only"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void loadWavFile(f);
          e.target.value = '';
        }}
      />

      <div className="lanes-outer" style={{ paddingRight: showOverlays ? '304px' : '0px' }}>
        <div className="lanes-container">
          {hasAudio && (
            <PlayheadScrubber
              progress={progress}
              onSeek={seekToProgress}
              leftInsetPx={13}
              rightInsetPx={13}
              frameLabel={`Audio Playhead — Mel Frame ${activeMelFrame}`}
            />
          )}

          {/* Lane 1: Raw Waveform */}
          <section className="signal-lane" aria-label="Raw Waveform">
            <div className="lane-header">
              <div className="lane-title-group">
                <span className="lane-title">Raw Waveform</span>
                <HelpTooltip
                  title="Raw PCM Waveform"
                  body="Displays the real 16kHz mono PCM samples from your microphone recording or uploaded audio file. Drag the red playhead to scrub and press Play (Space) to listen."
                  align="left"
                />
              </div>
              <span className="lane-meta mono-tabular">
                {hasAudio
                  ? `16kHz PCM · ${telemetry.pcmSamples.length.toLocaleString()} samples · ${telemetry.bufferDurationSec.toFixed(2)}s`
                  : 'No audio loaded'}
              </span>
            </div>
            <div className="lane-canvas-box waveform-box">
              <canvas ref={waveCanvasRef} className="full-canvas" />
              {!hasAudio && (
                <div className="lane-empty-overlay">
                  <p>Record with your microphone or upload a WAV file to inspect real audio.</p>
                  <div className="empty-actions">
                    <button
                      type="button"
                      className="empty-action-btn primary"
                      onClick={() => void toggleMicrophone()}
                    >
                      <Mic size={14} />
                      <span>{isMicActive ? 'Stop Recording' : 'Record Mic'}</span>
                    </button>
                    <button
                      type="button"
                      className="empty-action-btn"
                      onClick={() => quickFileInputRef.current?.click()}
                    >
                      <Upload size={14} />
                      <span>Upload WAV / JSON</span>
                    </button>
                  </div>
                </div>
              )}
            </div>
          </section>

          {/* Lane 2: Log-Mel Spectrogram (80 bins) */}
          <section className="signal-lane" aria-label="Log-Mel Spectrogram (80 bins)">
            <div className="lane-header">
              <div className="lane-title-group">
                <span className="lane-title">Log-Mel Spectrogram (80 bins)</span>
                <HelpTooltip
                  title="80-Bin Log-Mel Spectrogram"
                  body="Computed directly in your browser using a 512-point FFT, 25ms Hann window, and 10ms hop across 80 triangular mel bands (40Hz–8kHz). Brighter amber/coral regions show stronger acoustic energy."
                  align="left"
                />
              </div>
              <span className="lane-meta mono-tabular">
                {telemetry.melFrames > 0
                  ? `[${telemetry.melFrames}, ${telemetry.melBins}] · 10ms hop`
                  : '[0, 80] · awaiting audio'}
              </span>
            </div>
            <div className="lane-canvas-box mel-box">
              <canvas ref={melCanvasRef} className="full-canvas" />
              {!hasAudio && (
                <div className="lane-empty-overlay subtle">
                  <span>Spectrogram will appear here once audio is recorded or uploaded.</span>
                </div>
              )}
            </div>
          </section>

          {/* Optional Lane 3: Real MHSA & Conv1D ONLY when loaded from PyTorch telemetry JSON */}
          {activeBlock && (
            <section className="signal-lane" aria-label="Self-Attention and Depthwise Conv">
              <div className="lane-header">
                <div className="lane-title-group">
                  <span className="lane-title">
                    Self-Attention &amp; Depthwise Conv (Block {String(activeBlockIndex + 1).padStart(2, '0')})
                  </span>
                  <HelpTooltip
                    title="Extracted PyTorch Block Telemetry"
                    body="Rendered from your uploaded ConformerTelemetryExtractor JSON dump."
                    align="left"
                  />
                </div>
                <span className="lane-meta mono-tabular">
                  {hoveredArc
                    ? `H${hoveredArc.head + 1}: f${activeEncoderFrame} → f${hoveredArc.targetFrame} (${(hoveredArc.weight * 100).toFixed(1)}%)`
                    : `MHSA ${activeBlock.numHeads} heads`}
                </span>
              </div>
              <div className="lane-canvas-box attention-conv-box">
                <svg className="attention-arcs-svg" viewBox="0 0 1000 76" preserveAspectRatio="none">
                  {attentionArcs.map((arc, idx) => {
                    const x1 = (activeEncoderFrame / Math.max(1, telemetry.encoderFrames - 1)) * 1000;
                    const x2 = (arc.targetFrame / Math.max(1, telemetry.encoderFrames - 1)) * 1000;
                    const span = Math.abs(x2 - x1);
                    const midX = (x1 + x2) / 2;
                    const peakY = Math.max(5, 68 - Math.min(62, span * 0.14 + idx * 1.4));
                    return (
                      <g key={`arc-${arc.targetFrame}-${arc.head}`}>
                        <path
                          d={`M ${x1.toFixed(1)} 72 Q ${midX.toFixed(1)} ${peakY.toFixed(1)} ${x2.toFixed(1)} 72`}
                          fill="none"
                          stroke="#8B5CF6"
                          strokeWidth={Math.max(1.1, Math.min(3.0, 0.9 + arc.weight * 18))}
                          strokeOpacity={Math.max(0.28, Math.min(0.95, 0.35 + arc.weight * 8))}
                          onMouseEnter={() => setHoveredArc(arc)}
                          onMouseLeave={() => setHoveredArc(null)}
                        />
                      </g>
                    );
                  })}
                </svg>
              </div>
            </section>
          )}

          {/* Optional Lane 4: Real BPE Tokens ONLY when loaded from PyTorch telemetry JSON */}
          {telemetry.bpeLattice.length > 0 && (
            <section className="signal-lane tokens-lane" aria-label="Aligned Subword Tokens">
              <div className="lane-header">
                <span className="lane-title">Aligned Subword Tokens</span>
                <span className="lane-meta mono-tabular">
                  {telemetry.bpeLattice.length} tokens (from telemetry JSON)
                </span>
              </div>
              <div className="aligned-tokens-track">
                {telemetry.bpeLattice.map((tok) => {
                  const leftPct = (tok.startFrame / Math.max(1, telemetry.encoderFrames)) * 100;
                  const widthPct = Math.max(
                    5.5,
                    ((tok.endFrame - tok.startFrame) / Math.max(1, telemetry.encoderFrames)) * 100 - 0.8,
                  );
                  const isActive =
                    activeEncoderFrame >= tok.startFrame && activeEncoderFrame <= tok.endFrame;
                  return (
                    <button
                      key={tok.id}
                      type="button"
                      className={`aligned-token-box ${isActive ? 'active' : ''}`}
                      style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                      onClick={() => seekToFrame(tok.peakFrame)}
                    >
                      <span className="token-text mono-tabular">{tok.token}</span>
                    </button>
                  );
                })}
              </div>
            </section>
          )}
        </div>
      </div>

      {/* Right Floating Card: REAL ONNX 13-Head Intent Scores & Frame Acoustics */}
      {showOverlays && (
        <aside
          className="floating-telemetry-card variant-live-tensor"
          aria-label="Live ONNX Intent Output and Frame Acoustics"
        >
          <div className="telemetry-card-header">
            <h2 className="telemetry-card-title">ONNX INTENT &amp; ACOUSTICS</h2>
            <HelpTooltip
              title="Real ONNX Intent Output"
              body="Live probabilities from inherent.onnx running locally via WebGPU/WASM on your audio, plus real RMS dBFS at the active playhead frame. No synthetic weights."
              align="right"
            />
          </div>

          <div className="real-metrics-grid mono-tabular">
            <div className="real-metric-box">
              <span className="real-metric-label">Frame RMS</span>
              <span className="real-metric-value">
                {hasAudio && typeof activeRmsDb === 'number' ? `${activeRmsDb.toFixed(1)} dB` : '—'}
              </span>
            </div>
            <div className="real-metric-box">
              <span className="real-metric-label">ONNX Latency</span>
              <span className="real-metric-value">
                {telemetry.encoderLatencyMs !== null ? `${telemetry.encoderLatencyMs.toFixed(1)} ms` : '—'}
              </span>
            </div>
          </div>

          <div className="real-heads-list compact-heads-list">
            {!hasIntentScores ? (
              <p className="real-empty-note">
                {hasAudio
                  ? 'Press Play to hear the audio and watch live 13-head ONNX scores update in real time.'
                  : 'Record with Mic or upload WAV to score all 13 intent heads.'}
              </p>
            ) : (
              topRankedHeads.map((head) => {
                const score = telemetry.intentScores[head] ?? 0;
                const thresh = onnxStatus.thresholds[head] ?? 0.6;
                const hit = score >= thresh;
                return (
                  <div key={head} className={`real-head-item ${hit ? 'hit' : ''}`}>
                    <div className="real-head-top">
                      <span className="real-head-name">{compactHeadName(head)}</span>
                      <span className="real-head-val mono-tabular">{score.toFixed(2)}</span>
                    </div>
                    <div className="real-head-track">
                      <i style={{ width: `${Math.min(100, Math.max(0, score * 100))}%` }} />
                    </div>
                  </div>
                );
              })
            )}
          </div>

          <div className="telemetry-card-footer compact-card-foot mono-tabular">
            <span>{onnxStatus.provider.toUpperCase()}</span>
            <button
              type="button"
              className="view-all-heads-link"
              onClick={() => setActiveTab('output-ctc-lattice')}
            >
              All 13 Intents →
            </button>
          </div>
        </aside>
      )}
    </div>
  );
};
