import React, { useEffect, useMemo, useRef } from 'react';
import type { ConformerInspectorController } from '../../hooks/useConformerInspector';
import { HelpTooltip } from '../HelpTooltip';
import { PlayheadScrubber } from '../PlayheadScrubber';

interface Stage1SubsamplingTabProps {
  inspector: ConformerInspectorController;
}

function stage1MelCellColor(energy: number, binIndex: number, totalBins: number): string {
  const normBin = binIndex / totalBins;
  if (normBin > 0.72 && energy < 0.55) {
    return energy > 0.35 ? '#312E6B' : '#242154';
  }
  if (normBin < 0.36) {
    if (energy > 0.52) return '#10B981';
    if (energy > 0.34) return '#059669';
    if (energy > 0.2) return '#0F766E';
    return '#1E2952';
  }
  if (energy > 0.64) return '#EC4899';
  if (energy > 0.52) return '#D946EF';
  if (energy > 0.4) return '#06B6D4';
  if (energy > 0.28) return '#2563EB';
  return '#1E1B4B';
}

export const Stage1SubsamplingTab: React.FC<Stage1SubsamplingTabProps> = ({ inspector }) => {
  const {
    hasAudio,
    melSpectrogram,
    telemetry,
    activeEncoderFrame,
    activeMelFrame,
    progress,
    seekToProgress,
    seekToFrame,
    showOverlays,
    zoomLevel,
  } = inspector;

  const melGridCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Render real 80-bin 2D pixel-grid Log-Mel Spectrogram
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
    ctx.fillStyle = '#191640';
    ctx.fillRect(0, 0, width, height);

    const melFrames = telemetry.melFrames;
    const melBins = telemetry.melBins;
    if (melFrames === 0 || melSpectrogram.length === 0) return;

    const cellPitchX = zoomLevel >= 2 ? 7 : 5;
    const cellPitchY = height / 40;
    const cols = Math.floor(width / cellPitchX);

    for (let c = 0; c < cols; c++) {
      const normX = c / cols;
      const frameIdx = Math.min(melFrames - 1, Math.floor((normX / zoomLevel) * melFrames));

      for (let r = 0; r < 40; r++) {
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

    const activeX = progress * width;
    const windowW = Math.max(14, (4 / melFrames) * width * zoomLevel);
    ctx.fillStyle = 'rgba(34, 211, 238, 0.14)';
    ctx.fillRect(activeX - windowW / 2, 0, windowW, height);
  }, [melSpectrogram, telemetry.melFrames, telemetry.melBins, zoomLevel, progress]);

  // Real 4x strided frame windows (4 x 10ms mel frames = 40ms window)
  const stridedWindows = useMemo(() => {
    const T = telemetry.encoderFrames;
    if (T === 0 || telemetry.strideFrameEnergy.length === 0) return [];
    const visibleCount = Math.min(16, T);
    const blocks: Array<{
      slot: number;
      encFrame: number;
      melStart: number;
      melEnd: number;
      energy: number;
      isActive: boolean;
    }> = [];

    for (let i = 0; i < visibleCount; i++) {
      const encFrame = Math.min(T - 1, Math.round((i / Math.max(1, visibleCount - 1)) * (T - 1)));
      const melStart = encFrame * 4;
      const melEnd = Math.min(telemetry.melFrames - 1, melStart + 3);
      const energy = telemetry.strideFrameEnergy[encFrame] ?? 0;
      const isActive = Math.abs(activeEncoderFrame - encFrame) <= Math.ceil(T / (visibleCount * 2));
      blocks.push({ slot: i, encFrame, melStart, melEnd, energy, isActive });
    }
    return blocks;
  }, [telemetry.encoderFrames, telemetry.melFrames, telemetry.strideFrameEnergy, activeEncoderFrame]);

  // Real 16-band grouped spectrum at activeMelFrame (average of 5 consecutive mel bins each = 80 bins)
  const activeSpectrumBands = useMemo(() => {
    if (!hasAudio || telemetry.melFrames === 0) return [];
    const base = activeMelFrame * telemetry.melBins;
    const bands: Array<{ label: string; value: number }> = [];
    for (let g = 0; g < 16; g++) {
      const b0 = g * 5;
      let sum = 0;
      for (let k = 0; k < 5; k++) {
        sum += melSpectrogram[base + b0 + k] || 0;
      }
      bands.push({
        label: `B${String(b0 + 1).padStart(2, '0')}–${String(b0 + 5).padStart(2, '0')}`,
        value: sum / 5,
      });
    }
    return bands.reverse(); // High frequencies at top, low at bottom
  }, [hasAudio, telemetry.melFrames, telemetry.melBins, activeMelFrame, melSpectrogram]);

  return (
    <div className="workspace-stage light-studio stage1-workspace">
      <div className="stage1-lanes-wrap">
        {hasAudio && (
          <PlayheadScrubber
            progress={progress}
            onSeek={seekToProgress}
            leftInsetPx={0}
            rightInsetPx={0}
            frameLabel={`Stage 1 Playhead — Mel Frame ${activeMelFrame}`}
          />
        )}

        {/* Top Lane: High-Density 80-Bin 2D Pixel-Grid Log-Mel Spectrogram */}
        <section className="signal-lane stage1-mel-card" aria-label="80-Bin Log-Mel Spectrogram">
          <div className="lane-header">
            <div className="lane-title-group">
              <span className="lane-title">Log-Mel Spectrogram</span>
              <HelpTooltip
                title="80-Bin Log-Mel Pixel Grid"
                body="Low vocal frequencies appear at the bottom (emerald), mid-band formants in the center (cyan/magenta), and high frequencies at the top. Drag the red playhead to inspect any 10ms frame."
                align="left"
              />
            </div>
            <span className="lane-meta mono-tabular">
              {hasAudio ? `Frame #${activeMelFrame} · ${activeMelFrame * 10}ms` : 'No audio'}
            </span>
          </div>
          <div className="stage1-mel-lane">
            <canvas ref={melGridCanvasRef} className="stage1-mel-canvas" />
            {!hasAudio && (
              <div className="lane-empty-overlay dark">
                <span>Load or record audio to inspect the 80-bin Log-Mel spectrogram.</span>
              </div>
            )}
          </div>
        </section>

        {/* Bottom Lane: Real 4x Frame Grouping Track */}
        <section className="signal-lane stage1-subsampling-card" aria-label="4x Frame Grouping Track">
          <div className="lane-header">
            <div className="lane-title-group">
              <span className="lane-title">4× Frame Grouping</span>
              <HelpTooltip
                title="4x Time-Strided Frame Grouping"
                body="Each block groups 4 consecutive 10ms Log-Mel frames (40ms total, matching Conformer 4x Conv2D subsampling stride). Click any block to jump the playhead there."
                align="left"
                placement="top"
              />
            </div>
            <span className="lane-meta mono-tabular">
              {hasAudio ? `40ms · f${activeEncoderFrame}` : 'Awaiting audio'}
            </span>
          </div>

          <div className="stage1-subsampling-lane">
            <div className="cyan-blocks-rail" style={{ paddingRight: showOverlays ? '316px' : '16px' }}>
              {stridedWindows.map((blk) => (
                <button
                  key={blk.slot}
                  type="button"
                  className={`cyan-tensor-block ${blk.isActive ? 'active' : ''}`}
                  onClick={() => seekToFrame(blk.encFrame)}
                  style={{ opacity: 0.35 + blk.energy * 0.65 }}
                  aria-label={`Jump to 40ms encoder window ${blk.encFrame}, mean energy ${blk.energy.toFixed(2)}`}
                  title={`40ms Window #${blk.encFrame} ← Mel [${blk.melStart}..${blk.melEnd}] (${blk.energy.toFixed(2)})`}
                >
                  <span className="cyan-block-dots" aria-hidden="true" />
                </button>
              ))}
            </div>
          </div>
        </section>
      </div>

      {/* Right Floating Card: REAL 80-Bin Mel Frame Spectrum at Active Playhead */}
      {showOverlays && (
        <aside className="floating-telemetry-card variant-conv2d-kernel" aria-label="Active Frame 80-Bin Mel Spectrum">
          <div className="telemetry-card-header">
            <h2 className="telemetry-card-title">Frame Mel Spectrum</h2>
            <HelpTooltip
              title="Real 80-Bin Mel Spectrum"
              body="Actual normalized Log-Mel energy across all 80 frequency bins (grouped in 5-bin bands from high to low) at the current red playhead position."
              align="right"
            />
          </div>

          {!hasAudio ? (
            <p className="real-empty-note">
              No audio loaded. Record or upload a WAV file to inspect live mel-bin energies at each frame.
            </p>
          ) : (
            <div className="mel-bands-list">
              {activeSpectrumBands.map((band) => (
                <div key={band.label} className="mel-band-row">
                  <span className="mel-band-label mono-tabular">{band.label}</span>
                  <div className="mel-band-track">
                    <i style={{ width: `${Math.round(band.value * 100)}%` }} />
                  </div>
                  <span className="mel-band-val mono-tabular">{Math.round(band.value * 100)}</span>
                </div>
              ))}
            </div>
          )}

          <div className="telemetry-card-footer mono-tabular">
            {hasAudio
              ? `Mel Frame #${activeMelFrame} · ${(activeMelFrame * 10)}ms`
              : 'Awaiting audio'}
          </div>
        </aside>
      )}
    </div>
  );
};
