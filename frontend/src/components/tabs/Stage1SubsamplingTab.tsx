import React, { useEffect, useMemo, useRef } from 'react';
import type { ConformerInspectorController } from '../../hooks/useConformerInspector';
import { PlayheadScrubber } from '../PlayheadScrubber';
import { WeightMatrixCard } from '../WeightMatrixCard';

interface Stage1SubsamplingTabProps {
  inspector: ConformerInspectorController;
}

/**
 * Pixel-grid Log-Mel palette matching Reference Image 4 (20261203_120005733.png):
 * - High frequency / silent upper bins: dark navy (#1E1B4B / #252256)
 * - Mid-band formants: vivid magenta (#EC4899 / #DB2777) & electric cyan (#06B6D4 / #22D3EE)
 * - Low-band vocal fundamental energy: bright emerald (#10B981 / #34D399)
 */
function stage1MelCellColor(energy: number, binIndex: number, totalBins: number): string {
  const normBin = binIndex / totalBins; // 0 = lowest freq (bottom), 1 = highest freq (top)

  // Upper quiet bins stay crisp deep navy dot-matrix
  if (normBin > 0.72 && energy < 0.55) {
    return energy > 0.35 ? '#312E6B' : '#242154';
  }

  // Low-frequency band (bottom 35% of spectrogram): rich emerald green
  if (normBin < 0.36) {
    if (energy > 0.52) return '#10B981';
    if (energy > 0.34) return '#059669';
    if (energy > 0.2) return '#0F766E';
    return '#1E2952';
  }

  // Mid-band formants (36%..72%): vivid magenta peaks + cyan harmonics
  if (energy > 0.64) return '#EC4899';
  if (energy > 0.52) return '#D946EF';
  if (energy > 0.4) return '#06B6D4';
  if (energy > 0.28) return '#2563EB';
  return '#1E1B4B';
}

export const Stage1SubsamplingTab: React.FC<Stage1SubsamplingTabProps> = ({ inspector }) => {
  const {
    melSpectrogram,
    telemetry,
    activeEncoderFrame,
    activeBlockIndex,
    progress,
    seekToProgress,
    seekToFrame,
    conv2dKernelMatrix8x10,
    showOverlays,
    zoomLevel,
  } = inspector;

  const melGridCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Render high-density 2D pixel-grid 80-bin Log-Mel Spectrogram on <canvas>
  useEffect(() => {
    const canvas = melGridCanvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 1040;
    const height = canvas.clientHeight || 260;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.scale(dpr, dpr);
    // Deep navy matrix backdrop (#1E1B4B)
    ctx.fillStyle = '#191640';
    ctx.fillRect(0, 0, width, height);

    const melFrames = telemetry.melFrames;
    const melBins = telemetry.melBins; // 80 bins
    const cellPitchX = zoomLevel >= 2 ? 7 : 5;
    const cellPitchY = height / 40; // Render 40 crisp pixel rows representing 80 mel bins (2 bins per cell)
    const cols = Math.floor(width / cellPitchX);

    for (let c = 0; c < cols; c++) {
      const normX = c / cols;
      const frameIdx = Math.min(melFrames - 1, Math.floor((normX / zoomLevel) * melFrames));

      for (let r = 0; r < 40; r++) {
        // Flip Y so low frequencies (bin 0) are at bottom, high frequencies (bin 79) at top
        const binPair = (39 - r) * 2;
        const e =
          ((melSpectrogram[frameIdx * melBins + binPair] || 0) +
            (melSpectrogram[frameIdx * melBins + binPair + 1] || 0)) *
          0.5;
        ctx.fillStyle = stage1MelCellColor(e, binPair, melBins);
        ctx.fillRect(
          c * cellPitchX + 0.6,
          r * cellPitchY + 0.6,
          Math.max(1.5, cellPitchX - 1.2),
          Math.max(1.5, cellPitchY - 1.2),
        );
      }
    }

    // Subtle 4x compression highlight window right over the 4 active 10ms mel frames
    const activeX = progress * width;
    const windowW = Math.max(14, (4 / melFrames) * width * zoomLevel);
    ctx.fillStyle = 'rgba(34, 211, 238, 0.14)';
    ctx.fillRect(activeX - windowW / 2, 0, windowW, height);
  }, [melSpectrogram, telemetry.melFrames, telemetry.melBins, zoomLevel, progress]);

  // Visible 4x Conv2D subsampled 40ms glowing cyan tensor blocks (matching Ref Image 4 layout)
  const subsampledBlocks = useMemo(() => {
    const visibleCount = 15;
    const T = telemetry.encoderFrames;
    const blocks: Array<{
      slot: number;
      encFrame: number;
      melStart: number;
      melEnd: number;
      energy: number;
      isActive: boolean;
    }> = [];

    for (let i = 0; i < visibleCount; i++) {
      const encFrame = Math.min(T - 1, Math.round((i / visibleCount) * T));
      const melStart = encFrame * 4;
      const melEnd = Math.min(telemetry.melFrames - 1, melStart + 3);
      let norm = 0;
      const base = encFrame * telemetry.dModel;
      for (let d = 0; d < 16; d++) {
        norm += Math.abs(telemetry.subsampledFrames[base + d] || 0);
      }
      norm /= 16;
      const isActive =
        Math.abs(activeEncoderFrame - encFrame) <= Math.ceil(T / (visibleCount * 2));
      blocks.push({ slot: i, encFrame, melStart, melEnd, energy: norm, isActive });
    }
    return blocks;
  }, [telemetry, activeEncoderFrame]);

  return (
    <div className="workspace-stage light-studio stage1-workspace">
      <div className="stage1-lanes-wrap">
        {/* Continuous Red Playhead Scrubber spanning Top Log-Mel & Bottom 4x Conv2D track */}
        <PlayheadScrubber
          progress={progress}
          onSeek={seekToProgress}
          leftInsetPx={0}
          rightInsetPx={0}
          frameLabel={`Stage 1 Playhead — Mel Frame ${activeEncoderFrame * 4} → Conv2D Block ${activeEncoderFrame}`}
        />

        {/* Top Lane: High-Density 80-Bin 2D Pixel-Grid Log-Mel Spectrogram */}
        <section className="stage1-mel-lane" aria-label="80-Bin Log-Mel Spectrogram">
          <div className="stage1-lane-badge top-left mono-tabular">
            80-BIN LOG-MEL · 10ms STRIDE · MEL #{activeEncoderFrame * 4}..{activeEncoderFrame * 4 + 3}
          </div>
          <canvas ref={melGridCanvasRef} className="stage1-mel-canvas" />
        </section>

        {/* Bottom Lane: 4x Conv2D Subsampling Track (4x 10ms -> 1x 40ms cyan tensor block) */}
        <section className="stage1-subsampling-lane" aria-label="4x Conv2D Subsampling Track">
          {/* Horizontal studio guide lines matching Ref Image 4 */}
          <div className="subsampling-guide-lines" aria-hidden="true">
            <span />
            <span />
            <span />
            <span />
            <span />
          </div>

          {/* Left vertical navy dot-matrix acoustic edge strip (Ref Image 4 detail) */}
          <div className="left-dot-strip" aria-hidden="true" />

          {/* 4:1 Compression Funnel Indicator tied to active playhead */}
          <div
            className="compression-callout mono-tabular"
            style={{ left: `${Math.min(68, Math.max(6, progress * 100))}%` }}
          >
            4×10ms → 40ms Strided Block [f{activeEncoderFrame}]
          </div>

          {/* Discrete Glowing Cyan-Bordered 40ms Tensor Blocks */}
          <div className="cyan-blocks-rail" style={{ paddingRight: showOverlays ? '326px' : '24px' }}>
            {subsampledBlocks.map((blk) => (
              <button
                key={blk.slot}
                type="button"
                className={`cyan-tensor-block ${blk.isActive ? 'active' : ''}`}
                onClick={() => seekToFrame(blk.encFrame)}
                title={`40ms Encoder Frame #${blk.encFrame} ← Mel Frames [${blk.melStart}..${blk.melEnd}] (energy ${blk.energy.toFixed(2)})`}
              >
                <span className="cyan-block-dots" aria-hidden="true" />
              </button>
            ))}
          </div>
        </section>
      </div>

      {/* Right Floating Overlay Card: CONV2D SUBSAMPLING KERNEL (8x10 numerical matrix) */}
      {showOverlays && (
        <WeightMatrixCard
          title="CONV2D SUBSAMPLING KERNEL"
          matrix={conv2dKernelMatrix8x10}
          variant="conv2d-kernel"
          activeFrame={activeEncoderFrame}
          blockIndex={activeBlockIndex}
        />
      )}
    </div>
  );
};
