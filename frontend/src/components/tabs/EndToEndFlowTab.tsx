import React, { useEffect, useMemo, useRef, useState } from 'react';
import type { ConformerInspectorController } from '../../hooks/useConformerInspector';
import { PlayheadScrubber } from '../PlayheadScrubber';
import { WeightMatrixCard } from '../WeightMatrixCard';

interface EndToEndFlowTabProps {
  inspector: ConformerInspectorController;
}

/** Map normalized energy [0..1] into thermal indigo -> teal -> amber -> coral palette (Ref Image 1) */
function thermalSpectrogramRgb(v: number): [number, number, number] {
  if (v < 0.22) {
    // Deep indigo (#1E1B4B -> #3730A3)
    const t = v / 0.22;
    return [Math.round(30 + t * 35), Math.round(27 + t * 30), Math.round(85 + t * 88)];
  }
  if (v < 0.5) {
    // Indigo -> Teal (#0D9488 / #14B8A6)
    const t = (v - 0.22) / 0.28;
    return [Math.round(65 - t * 48), Math.round(57 + t * 115), Math.round(173 - t * 28)];
  }
  if (v < 0.78) {
    // Teal -> Amber (#F59E0B / #FBBF24)
    const t = (v - 0.5) / 0.28;
    return [Math.round(17 + t * 228), Math.round(172 + t * 12), Math.round(145 - t * 125)];
  }
  // Amber -> Coral (#F97316 / #FB7185)
  const t = (v - 0.78) / 0.22;
  return [Math.round(245 + t * 6), Math.round(184 - t * 82), Math.round(20 + t * 38)];
}

export const EndToEndFlowTab: React.FC<EndToEndFlowTabProps> = ({ inspector }) => {
  const {
    pcmSamples,
    melSpectrogram,
    telemetry,
    activeBlock,
    activeBlockIndex,
    activeEncoderFrame,
    progress,
    seekToProgress,
    seekToFrame,
    liveWeightMatrix8x8,
    showOverlays,
    zoomLevel,
    searchQuery,
  } = inspector;

  const waveCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const melCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hoveredArc, setHoveredArc] = useState<{ targetFrame: number; weight: number; head: number } | null>(null);

  // Draw Lane 1: Pixel-quantized emerald-green waveform over subtle dot-matrix grid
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

    // Subtle studio dot-matrix background grid
    ctx.fillStyle = '#CBD5E1';
    for (let x = 8; x < width; x += 12) {
      for (let y = 8; y < height; y += 12) {
        ctx.fillRect(x, y, 1.3, 1.3);
      }
    }

    // Center zero-crossing rule
    const midY = height / 2;
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(width, midY);
    ctx.stroke();

    // Pixel-quantized emerald vertical bars
    const barStep = 4;
    const barW = 2.6;
    const numBars = Math.floor(width / barStep);
    const visibleSamples = Math.max(1, Math.floor(pcmSamples.length / zoomLevel));
    const samplesPerBar = Math.max(1, Math.floor(visibleSamples / numBars));

    for (let i = 0; i < numBars; i++) {
      const start = i * samplesPerBar;
      let peak = 0;
      for (let s = 0; s < samplesPerBar; s += 2) {
        const val = Math.abs(pcmSamples[start + s] || 0);
        if (val > peak) peak = val;
      }
      const quantAmp = Math.max(2, Math.round((peak * (height * 0.44)) / 3) * 3);
      const x = i * barStep + 0.5;
      const isNearPlayhead = Math.abs(i / numBars - progress) < 0.025;

      // Upper & lower quantized segments
      ctx.fillStyle = isNearPlayhead ? '#059669' : '#10B981';
      ctx.fillRect(x, midY - quantAmp, barW, quantAmp * 2);

      // Highlight inner bright mint core
      const coreH = Math.max(2, Math.round(quantAmp * 0.52));
      ctx.fillStyle = '#34D399';
      ctx.fillRect(x, midY - coreH, barW, coreH * 2);
    }
  }, [pcmSamples, zoomLevel, progress]);

  // Draw Lane 2: Segmented vertical time-slice Log-Mel Spectrogram (80 bins)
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
    const numSlices = 14; // Distinct segmented vertical blocks like Ref Image 1
    const sliceGap = 4;
    const sliceWidth = (width - sliceGap * (numSlices - 1)) / numSlices;
    const colsPerSlice = 10;
    const rowSteps = 20; // Visually crisp 80->20 grouped thermal rows
    const cellH = height / rowSteps;

    for (let s = 0; s < numSlices; s++) {
      const sx = s * (sliceWidth + sliceGap);
      const cellW = sliceWidth / colsPerSlice;

      for (let c = 0; c < colsPerSlice; c++) {
        const normX = (s * colsPerSlice + c) / (numSlices * colsPerSlice);
        const fIdx = Math.min(melFrames - 1, Math.floor((normX / zoomLevel) * melFrames));

        for (let r = 0; r < rowSteps; r++) {
          // Average 4 mel bins per rendered pixel block (80 bins total)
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

      // Crisp 1px border around each segmented spectral slice
      ctx.strokeStyle = 'rgba(15, 23, 42, 0.14)';
      ctx.lineWidth = 1;
      ctx.strokeRect(sx + 0.5, 0.5, sliceWidth - 1, height - 1);
    }
  }, [melSpectrogram, telemetry.melFrames, telemetry.melBins, zoomLevel]);

  // Compute top attended arcs from activeEncoderFrame using activeBlock.mhsaWeights
  const attentionArcs = useMemo(() => {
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
      arcs.push({ targetFrame: k, weight: maxW, head: bestH });
    }

    arcs.sort((a, b) => b.weight - a.weight);
    return arcs.slice(0, 12);
  }, [activeBlock, activeEncoderFrame, telemetry.encoderFrames]);

  // 28 rounded Conv1D activation bars across Lane 3
  const convBars = useMemo(() => {
    const count = 28;
    const T = telemetry.encoderFrames;
    const bars: Array<{ idx: number; norm: number; frameStart: number; active: boolean }> = [];
    for (let i = 0; i < count; i++) {
      const fStart = Math.floor((i / count) * T);
      const fEnd = Math.max(fStart + 1, Math.floor(((i + 1) / count) * T));
      let avg = 0;
      for (let f = fStart; f < fEnd; f++) {
        avg += activeBlock.conv1dActivations[f] || 0;
      }
      avg /= fEnd - fStart;
      bars.push({
        idx: i,
        norm: avg,
        frameStart: fStart,
        active: activeEncoderFrame >= fStart && activeEncoderFrame < fEnd,
      });
    }
    return bars;
  }, [activeBlock, activeEncoderFrame, telemetry.encoderFrames]);

  const queryLower = searchQuery.trim().toLowerCase();

  return (
    <div className="workspace-stage light-studio end-to-end-stage">
      <div className="lanes-outer" style={{ paddingRight: showOverlays ? '304px' : '0px' }}>
        <div className="lanes-container">
          {/* Continuous Red Playhead Scrubber aligned exactly with the 4 horizontal signal lanes */}
          <PlayheadScrubber
            progress={progress}
            onSeek={seekToProgress}
            leftInsetPx={13}
            rightInsetPx={13}
            frameLabel={`End-to-End Playhead — Encoder Frame ${activeEncoderFrame}`}
          />

        {/* Lane 1: Raw Waveform */}
        <section className="signal-lane" aria-label="Raw Waveform">
          <div className="lane-header">
            <span className="lane-title">Raw Waveform</span>
            <span className="lane-meta mono-tabular">
              16kHz PCM · {telemetry.pcmSamples.length.toLocaleString()} samples
            </span>
          </div>
          <div className="lane-canvas-box waveform-box">
            <canvas ref={waveCanvasRef} className="full-canvas" />
          </div>
        </section>

        {/* Lane 2: Log-Mel Spectrogram (80 bins) */}
        <section className="signal-lane" aria-label="Log-Mel Spectrogram (80 bins)">
          <div className="lane-header">
            <span className="lane-title">Log-Mel Spectrogram (80 bins)</span>
            <span className="lane-meta mono-tabular">
              [{telemetry.melFrames}, {telemetry.melBins}] · 10ms hop
            </span>
          </div>
          <div className="lane-canvas-box mel-box">
            <canvas ref={melCanvasRef} className="full-canvas" />
          </div>
          <div className="lane-markers-strip mono-tabular">
            {telemetry.bpeLattice.map((tok) => (
              <span
                key={`marker-${tok.id}`}
                className="frame-marker-tick"
                style={{ left: `${(tok.startFrame / telemetry.encoderFrames) * 100}%` }}
              >
                f{tok.startFrame}
              </span>
            ))}
          </div>
        </section>

        {/* Lane 3: Self-Attention & Depthwise Conv */}
        <section className="signal-lane" aria-label="Self-Attention and Depthwise Conv">
          <div className="lane-header">
            <span className="lane-title">
              Self-Attention &amp; Depthwise Conv (Block {String(activeBlockIndex + 1).padStart(2, '0')})
            </span>
            <span className="lane-meta mono-tabular">
              {hoveredArc
                ? `H${hoveredArc.head + 1}: f${activeEncoderFrame} → f${hoveredArc.targetFrame} (${(hoveredArc.weight * 100).toFixed(1)}%)`
                : `MHSA ${activeBlock.numHeads} heads · Conv1D K=31 GLU`}
            </span>
          </div>

          <div className="lane-canvas-box attention-conv-box">
            {/* Interactive Purple Bezier Attention Arcs SVG */}
            <svg
              className="attention-arcs-svg"
              viewBox="0 0 1000 76"
              preserveAspectRatio="none"
              aria-label="Multi-head self-attention arcs"
            >
              <defs>
                <linearGradient id="purpleArcGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                  <stop offset="0%" stopColor="#A855F7" stopOpacity="0.88" />
                  <stop offset="50%" stopColor="#C084FC" stopOpacity="0.95" />
                  <stop offset="100%" stopColor="#7C3AED" stopOpacity="0.82" />
                </linearGradient>
              </defs>
              {attentionArcs.map((arc, idx) => {
                const x1 = (activeEncoderFrame / (telemetry.encoderFrames - 1)) * 1000;
                const x2 = (arc.targetFrame / (telemetry.encoderFrames - 1)) * 1000;
                const span = Math.abs(x2 - x1);
                const midX = (x1 + x2) / 2;
                const peakY = Math.max(5, 68 - Math.min(62, span * 0.14 + idx * 1.4));
                const strokeW = Math.max(1.1, Math.min(3.0, 0.9 + arc.weight * 18));
                const opacity = Math.max(0.28, Math.min(0.95, 0.35 + arc.weight * 8));
                return (
                  <g key={`arc-${arc.targetFrame}-${arc.head}`}>
                    <path
                      d={`M ${x1.toFixed(1)} 72 Q ${midX.toFixed(1)} ${peakY.toFixed(1)} ${x2.toFixed(1)} 72`}
                      fill="none"
                      stroke="url(#purpleArcGrad)"
                      strokeWidth={strokeW}
                      strokeOpacity={opacity}
                      className="attention-arc-path"
                      onMouseEnter={() => setHoveredArc(arc)}
                      onMouseLeave={() => setHoveredArc(null)}
                    />
                    <circle cx={x2} cy={72} r={2.8} fill="#8B5CF6" opacity={opacity} />
                  </g>
                );
              })}
            </svg>

            {/* Anchored Rounded Purple Conv1D Activation Bars */}
            <div className="conv1d-bars-row">
              {convBars.map((bar) => (
                <button
                  key={bar.idx}
                  type="button"
                  className={`conv1d-bar-pill ${bar.active ? 'active' : ''}`}
                  style={{
                    opacity: 0.35 + bar.norm * 0.65,
                    height: `${Math.round(10 + bar.norm * 10)}px`,
                  }}
                  onClick={() => seekToFrame(bar.frameStart)}
                  title={`Conv1D Frame ${bar.frameStart}: norm ${bar.norm.toFixed(2)}`}
                />
              ))}
            </div>
          </div>
        </section>

        {/* Lane 4: Aligned Subword Tokens */}
        <section className="signal-lane tokens-lane" aria-label="Aligned Subword Tokens">
          <div className="lane-header">
            <span className="lane-title">Aligned Subword Tokens</span>
            <span className="lane-meta mono-tabular">
              BPE Alignment · {telemetry.bpeLattice.length} tokens
            </span>
          </div>

          <div className="aligned-tokens-track">
            {telemetry.bpeLattice.map((tok) => {
              const leftPct = (tok.startFrame / telemetry.encoderFrames) * 100;
              const widthPct = Math.max(
                5.5,
                ((tok.endFrame - tok.startFrame) / telemetry.encoderFrames) * 100 - 0.8,
              );
              const isActive =
                activeEncoderFrame >= tok.startFrame && activeEncoderFrame <= tok.endFrame;
              const isSearchHit =
                queryLower.length > 0 && tok.token.toLowerCase().includes(queryLower);

              return (
                <button
                  key={tok.id}
                  type="button"
                  className={`aligned-token-box ${isActive ? 'active' : ''} ${isSearchHit ? 'search-hit' : ''}`}
                  style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                  onClick={() => seekToFrame(tok.peakFrame)}
                  title={`${tok.token} · Frames [${tok.startFrame}..${tok.endFrame}] · Conf ${(tok.confidence * 100).toFixed(0)}%`}
                >
                  <span className="token-text mono-tabular">{tok.token}</span>
                </button>
              );
            })}
          </div>
        </section>
        </div>
      </div>

      {/* Right Floating Overlay Card: LIVE TENSOR & WEIGHT MATRIX (8x8) */}
      {showOverlays && (
        <WeightMatrixCard
          title="LIVE TENSOR & WEIGHT MATRIX"
          matrix={liveWeightMatrix8x8}
          variant="live-tensor"
          activeFrame={activeEncoderFrame}
          blockIndex={activeBlockIndex}
          footerMeta={`Encoder: ${telemetry.encoderLatencyMs.toFixed(1)}ms | Frame: [1, ${telemetry.encoderFrames}, ${telemetry.dModel}]`}
        />
      )}
    </div>
  );
};
