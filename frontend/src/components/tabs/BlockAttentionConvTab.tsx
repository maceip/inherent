import React, { useEffect, useMemo, useRef, useState } from 'react';
import type { ConformerInspectorController } from '../../hooks/useConformerInspector';
import { PlayheadScrubber } from '../PlayheadScrubber';

interface BlockAttentionConvTabProps {
  inspector: ConformerInspectorController;
}

export const BlockAttentionConvTab: React.FC<BlockAttentionConvTabProps> = ({ inspector }) => {
  const {
    telemetry,
    activeBlock,
    activeBlockIndex,
    activeEncoderFrame,
    progress,
    seekToProgress,
    showOverlays,
  } = inspector;

  const convCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [selectedHead, setSelectedHead] = useState<number | 'all'>('all');

  // Compute live Macaron Residual Flow percentages & L2 norms from active block + frame modulation
  const residualFlow = useMemo(() => {
    const norms = activeBlock.residualNorms;
    const fMod = 0.88 + 0.24 * (activeBlock.conv1dActivations[activeEncoderFrame] ?? 0.5);
    const ffn1 = norms.ffn1 * (0.95 + 0.08 * Math.sin(activeEncoderFrame * 0.25));
    const mhsa = norms.mhsa * (0.94 + 0.12 * Math.cos(activeEncoderFrame * 0.18));
    const conv = norms.conv1d * fMod;
    const ffn2 = norms.ffn2 * (0.96 + 0.07 * Math.sin(activeEncoderFrame * 0.31));
    const total = ffn1 + mhsa + conv + ffn2 || 1;

    return [
      {
        step: '1. FFN (0.5x)',
        sharePct: `${Math.round((ffn1 / total) * 100)}%`,
        scale: '0.5×',
        normVal: `${ffn1.toFixed(2)}`,
        variant: 'pink',
      },
      {
        step: '2. Multi-Head Attn',
        sharePct: `${Math.round((mhsa / total) * 100)}%`,
        scale: `${activeBlock.numHeads}H`,
        normVal: `${mhsa.toFixed(2)}`,
        variant: 'lavender',
      },
      {
        step: '3. Conv1D + GLU',
        sharePct: `${Math.round((conv / total) * 100)}%`,
        scale: 'K=31',
        normVal: `${conv.toFixed(2)}`,
        variant: 'amber',
      },
      {
        step: '4. FFN (0.5x) + LayerNorm',
        sharePct: `${Math.round((ffn2 / total) * 100)}%`,
        scale: 'LN',
        normVal: `${ffn2.toFixed(2)}`,
        variant: 'mint',
      },
    ];
  }, [activeBlock, activeEncoderFrame]);

  // Generate glowing intersecting cyan & magenta MHSA ribbons converging cleanly to playhead (Ref Image 3)
  const mhsaRibbons = useMemo(() => {
    const T = telemetry.encoderFrames;
    const px = progress * 1000;
    const midY = 128;
    const headsToDraw =
      selectedHead === 'all'
        ? Array.from({ length: activeBlock.numHeads }, (_, i) => i)
        : [selectedHead];

    const paths: Array<{
      id: string;
      d: string;
      color: string;
      opacity: number;
      width: number;
      head: number;
    }> = [];

    headsToDraw.forEach((h, idx) => {
      const isCyan = h % 2 === 0;
      const color = isCyan ? '#22D3EE' : '#E879F9';
      // Sample attention strength from activeEncoderFrame for this head
      const rowStart = h * T * T + activeEncoderFrame * T;
      const leftAnchor = Math.max(20, px - 140 - h * 46);
      const rightAnchor = Math.min(980, px + 120 + (7 - h) * 42);

      const leftK = Math.min(T - 1, Math.max(0, Math.round((leftAnchor / 1000) * (T - 1))));
      const rightK = Math.min(T - 1, Math.max(0, Math.round((rightAnchor / 1000) * (T - 1))));
      const wL = activeBlock.mhsaWeights[rowStart + leftK] || 0.04;
      const wR = activeBlock.mhsaWeights[rowStart + rightK] || 0.04;
      const amp = 44 + ((h * 19 + activeBlockIndex * 7) % 52) + (wL + wR) * 140;

      // Upper symmetric wave ribbon
      const cp1x = (leftAnchor + px) * 0.5;
      const cp2x = (px + rightAnchor) * 0.5;
      paths.push({
        id: `rib-top-${h}-${idx}`,
        d: `M 16 ${midY} C ${leftAnchor * 0.65} ${midY - amp * 0.72}, ${cp1x} ${midY + amp * 0.55}, ${px.toFixed(1)} ${midY - amp * 0.82} C ${cp2x} ${midY - amp * 0.6}, ${rightAnchor} ${midY + amp * 0.4}, 985 ${midY}`,
        color,
        opacity: 0.62 + Math.min(0.35, wL * 4),
        width: 1.5 + (h % 3) * 0.45,
        head: h,
      });

      // Lower counter-phase wave ribbon
      paths.push({
        id: `rib-bot-${h}-${idx}`,
        d: `M 16 ${midY} C ${leftAnchor * 0.72} ${midY + amp * 0.65}, ${cp1x} ${midY - amp * 0.5}, ${px.toFixed(1)} ${midY + amp * 0.78} C ${cp2x} ${midY + amp * 0.52}, ${rightAnchor} ${midY - amp * 0.35}, 985 ${midY}`,
        color,
        opacity: 0.48 + Math.min(0.35, wR * 4),
        width: 1.3 + ((h + 1) % 2) * 0.4,
        head: h,
      });
    });

    // Sharp focal peak cusp meeting the red playhead diamond at the top edge (signature Ref Image 3 motif!)
    paths.push({
      id: 'playhead-focus-cusp-l',
      d: `M ${Math.max(20, px - 180).toFixed(1)} ${midY} Q ${(px - 28).toFixed(1)} ${midY - 35} ${px.toFixed(1)} 16`,
      color: '#E879F9',
      opacity: 0.9,
      width: 1.7,
      head: 0,
    });
    paths.push({
      id: 'playhead-focus-cusp-r',
      d: `M ${px.toFixed(1)} 16 Q ${(px + 28).toFixed(1)} ${midY - 35} ${Math.min(980, px + 180).toFixed(1)} ${midY}`,
      color: '#E879F9',
      opacity: 0.9,
      width: 1.7,
      head: 1,
    });

    return paths;
  }, [activeBlock, activeBlockIndex, activeEncoderFrame, progress, selectedHead, telemetry.encoderFrames]);

  // Render Bottom Panel: LOCAL 1D DEPTHWISE CONVOLUTION (K=31, GLU) on dark <canvas>
  useEffect(() => {
    const canvas = convCanvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 1000;
    const height = canvas.clientHeight || 200;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);

    const midY = height * 0.57;
    const T = telemetry.encoderFrames;
    const barCount = Math.floor(width / 5.5);

    // Subtle horizontal centerline
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(12, midY);
    ctx.lineTo(width - 12, midY);
    ctx.stroke();

    // Receptive-field K=31 bracket annotations above the waveform bars (exact Ref Image 3 motif!)
    const drawBracket = (x1: number, x2: number, y: number, ticks: number[]) => {
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.55)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x1, y + 18);
      ctx.lineTo(x1, y);
      ctx.lineTo(x2, y);
      ctx.lineTo(x2, y + 18);
      ticks.forEach((tx) => {
        ctx.moveTo(tx, y);
        ctx.lineTo(tx, y + 14);
      });
      ctx.stroke();

      // Open square marker node on the bracket rail
      const sqX = x1 + (x2 - x1) * 0.62;
      ctx.fillStyle = '#1B222D';
      ctx.fillRect(sqX - 4, y - 4, 8, 8);
      ctx.strokeStyle = 'rgba(186, 200, 220, 0.8)';
      ctx.strokeRect(sqX - 4, y - 4, 8, 8);
    };

    drawBracket(width * 0.16, width * 0.49, 26, [width * 0.24, width * 0.34, width * 0.44]);
    drawBracket(width * 0.53, width * 0.72, 26, [width * 0.57, width * 0.68]);

    // Symmetric glowing vertical Conv1D GLU activation bars
    for (let i = 0; i < barCount; i++) {
      const u = i / barCount;
      const encIdx = Math.min(T - 1, Math.floor(u * T));
      const act = activeBlock.conv1dActivations[encIdx] ?? 0.3;
      const harmonic = 0.62 + 0.38 * Math.abs(Math.sin(i * 0.48 + activeBlockIndex * 0.7));
      const barH = Math.max(4, act * harmonic * (height * 0.42));
      const x = 14 + i * ((width - 28) / barCount);

      // Electric cobalt/cyan on left transitioning to luminous magenta/violet in high GLU region (Ref Image 3)
      const isMagentaZone = u > 0.63 || (Math.abs(u - progress) < 0.045 && act > 0.7);
      const isPeakBar = i % 11 === 0 && act > 0.55;

      ctx.save();
      if (isMagentaZone) {
        ctx.strokeStyle = '#E879F9';
        ctx.shadowColor = '#D946EF';
        ctx.shadowBlur = 10;
      } else if (isPeakBar) {
        ctx.strokeStyle = '#38BDF8';
        ctx.shadowColor = '#22D3EE';
        ctx.shadowBlur = 10;
      } else {
        ctx.strokeStyle = '#3B82F6';
        ctx.shadowColor = '#2563EB';
        ctx.shadowBlur = 6;
      }

      ctx.lineWidth = isPeakBar ? 2.8 : 2.1;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(x, midY - barH);
      ctx.lineTo(x, midY + barH);
      ctx.stroke();

      // Bright white-tinted tip dot on prominent activation spikes
      if (isPeakBar || (isMagentaZone && barH > height * 0.26)) {
        ctx.fillStyle = isMagentaZone ? '#F5D0FE' : '#BAE6FD';
        ctx.beginPath();
        ctx.arc(x, midY - barH, 2.2, 0, Math.PI * 2);
        ctx.arc(x, midY + barH, 2.2, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }
  }, [activeBlock, activeBlockIndex, telemetry.encoderFrames, progress]);

  return (
    <div className="workspace-stage dark-studio block-attention-stage">
      <div className="dark-panels-stack">
        {/* Continuous Red Playhead Scrubber spanning both dark panels */}
        <PlayheadScrubber
          progress={progress}
          onSeek={seekToProgress}
          leftInsetPx={16}
          rightInsetPx={16}
          frameLabel={`Block ${String(activeBlockIndex + 1).padStart(2, '0')} Playhead — Frame ${activeEncoderFrame}`}
        />

        {/* Top Dark Panel: GLOBAL MULTI-HEAD SELF-ATTENTION (MHSA) */}
        <section className="dark-telemetry-panel mhsa-panel" aria-label="Global Multi-Head Self-Attention">
          <div className="dark-panel-header">
            <h2 className="dark-panel-title">GLOBAL MULTI-HEAD SELF-ATTENTION (MHSA)</h2>
            <div className="head-filter-pills" role="group" aria-label="Attention Head Filter">
              <button
                type="button"
                className={`head-pill ${selectedHead === 'all' ? 'active' : ''}`}
                onClick={() => setSelectedHead('all')}
              >
                All {activeBlock.numHeads}H
              </button>
              {Array.from({ length: activeBlock.numHeads }, (_, h) => (
                <button
                  key={h}
                  type="button"
                  className={`head-pill ${selectedHead === h ? 'active' : ''}`}
                  onClick={() => setSelectedHead(h)}
                >
                  H{h + 1}
                </button>
              ))}
            </div>
          </div>

          <svg
            className="mhsa-ribbons-svg"
            viewBox="0 0 1000 256"
            preserveAspectRatio="none"
            aria-label="Glowing multi-head self-attention ribbons"
          >
            <defs>
              <filter id="neonGlow" x="-15%" y="-15%" width="130%" height="130%">
                <feGaussianBlur stdDeviation="3.2" result="blur" />
                <feMerge>
                  <feMergeNode in="blur" />
                  <feMergeNode in="SourceGraphic" />
                </feMerge>
              </filter>
            </defs>

            {/* Subtle background horizontal audio envelope centerline */}
            <line x1="16" y1="128" x2="984" y2="128" stroke="rgba(148,163,184,0.18)" strokeWidth="1" />
            {Array.from({ length: 120 }, (_, i) => {
              const x = 18 + i * 8;
              const h = 4 + (activeBlock.conv1dActivations[i % telemetry.encoderFrames] ?? 0.2) * 18;
              return (
                <line
                  key={`bg-tick-${i}`}
                  x1={x}
                  y1={128 - h}
                  x2={x}
                  y2={128 + h}
                  stroke="rgba(100, 116, 139, 0.24)"
                  strokeWidth="1.2"
                />
              );
            })}

            {/* Luminous cyan & magenta bezier attention waves */}
            <g filter="url(#neonGlow)">
              {mhsaRibbons.map((rib) => (
                <path
                  key={rib.id}
                  d={rib.d}
                  fill="none"
                  stroke={rib.color}
                  strokeWidth={rib.width}
                  strokeOpacity={rib.opacity}
                  strokeLinecap="round"
                />
              ))}
            </g>
          </svg>
        </section>

        {/* Bottom Dark Panel: LOCAL 1D DEPTHWISE CONVOLUTION (K=31, GLU) */}
        <section className="dark-telemetry-panel conv1d-panel" aria-label="Local 1D Depthwise Convolution">
          <div className="dark-panel-header">
            <h2 className="dark-panel-title">LOCAL 1D DEPTHWISE CONVOLUTION (K=31, GLU)</h2>
            <span className="dark-panel-meta mono-tabular">
              Block {String(activeBlockIndex + 1).padStart(2, '0')} · Frame #{activeEncoderFrame} · GLU Norm{' '}
              {(activeBlock.conv1dActivations[activeEncoderFrame] ?? 0).toFixed(2)}
            </span>
          </div>
          <div className="conv1d-canvas-wrap">
            <canvas ref={convCanvasRef} className="full-canvas" />
          </div>
        </section>
      </div>

      {/* Right Floating White Overlay Card: MACARON RESIDUAL FLOW (Ref Image 3) */}
      {showOverlays && (
        <aside className="floating-telemetry-card macaron-card" aria-label="Macaron Residual Flow">
          <div className="telemetry-card-header">
            <h2 className="telemetry-card-title">MACARON RESIDUAL FLOW</h2>
          </div>

          <div className="macaron-stack">
            {residualFlow.map((item, idx) => (
              <React.Fragment key={item.step}>
                <div className={`macaron-pill-row variant-${item.variant}`}>
                  <span className="macaron-step-label">{item.step}</span>
                  <div className="macaron-metrics mono-tabular">
                    <span className="metric-primary">{item.sharePct}</span>
                    <span className="metric-sub">{item.scale}</span>
                    <span className="metric-norm">‖{item.normVal}‖</span>
                  </div>
                </div>
                {idx < residualFlow.length - 1 && (
                  <div className="macaron-flow-arrow" aria-hidden="true">
                    ↓
                  </div>
                )}
              </React.Fragment>
            ))}
          </div>
        </aside>
      )}
    </div>
  );
};
