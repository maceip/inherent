import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Upload } from 'lucide-react';
import type { ConformerInspectorController } from '../../hooks/useConformerInspector';
import { HelpTooltip } from '../HelpTooltip';
import { PlayheadScrubber } from '../PlayheadScrubber';

interface BlockAttentionConvTabProps {
  inspector: ConformerInspectorController;
}

export const BlockAttentionConvTab: React.FC<BlockAttentionConvTabProps> = ({ inspector }) => {
  const {
    telemetry,
    activeBlock,
    activeBlockIndex,
    setActiveBlockIndex,
    activeEncoderFrame,
    progress,
    seekToProgress,
    showOverlays,
    loadWavFile,
  } = inspector;

  const convCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedHead, setSelectedHead] = useState<number | 'all'>('all');

  // Real per-frame Macaron residual norms (from live inherent.onnx or uploaded PyTorch JSON)
  const residualFlow = useMemo(() => {
    if (!activeBlock) return [];
    let ffn1 = activeBlock.residualNorms.ffn1;
    let mhsa = activeBlock.residualNorms.mhsa;
    let conv1d = activeBlock.residualNorms.conv1d;
    let ffn2 = activeBlock.residualNorms.ffn2;

    if (activeBlock.frameResidualNorms && activeBlock.frameResidualNorms.length >= (activeEncoderFrame + 1) * 4) {
      const base = activeEncoderFrame * 4;
      ffn1 = activeBlock.frameResidualNorms[base] ?? ffn1;
      mhsa = activeBlock.frameResidualNorms[base + 1] ?? mhsa;
      conv1d = activeBlock.frameResidualNorms[base + 2] ?? conv1d;
      ffn2 = activeBlock.frameResidualNorms[base + 3] ?? ffn2;
    }

    const total = ffn1 + mhsa + conv1d + ffn2 || 1;

    return [
      {
        step: '1. FFN (0.5x)',
        sharePct: `${Math.round((ffn1 / total) * 100)}%`,
        scale: '0.5×',
        normVal: ffn1.toFixed(2),
        variant: 'pink',
      },
      {
        step: '2. Multi-Head Attn',
        sharePct: `${Math.round((mhsa / total) * 100)}%`,
        scale: `${activeBlock.numHeads}H`,
        normVal: mhsa.toFixed(2),
        variant: 'lavender',
      },
      {
        step: '3. Conv1D + GLU',
        sharePct: `${Math.round((conv1d / total) * 100)}%`,
        scale: 'K=31',
        normVal: conv1d.toFixed(2),
        variant: 'amber',
      },
      {
        step: '4. FFN (0.5x) + LN',
        sharePct: `${Math.round((ffn2 / total) * 100)}%`,
        scale: 'LN',
        normVal: ffn2.toFixed(2),
        variant: 'mint',
      },
    ];
  }, [activeBlock, activeEncoderFrame]);

  // Real MHSA attention arcs strictly from loaded PyTorch block weights
  const mhsaArcs = useMemo(() => {
    if (!activeBlock || telemetry.encoderFrames <= 1 || activeBlock.mhsaWeights.length === 0) {
      return [];
    }
    const T = telemetry.encoderFrames;
    const heads =
      selectedHead === 'all'
        ? Array.from({ length: activeBlock.numHeads }, (_, i) => i)
        : [selectedHead];
    const x1 = (activeEncoderFrame / (T - 1)) * 960 + 20;
    const paths: Array<{ id: string; d: string; color: string; opacity: number; width: number }> = [];

    heads.forEach((h) => {
      const color = h % 2 === 0 ? '#0891B2' : '#9333EA';
      const rowStart = h * T * T + activeEncoderFrame * T;
      const candidates: Array<{ k: number; w: number }> = [];
      let maxW = 0;
      for (let k = 0; k < T; k++) {
        if (k === activeEncoderFrame) continue;
        const w = activeBlock.mhsaWeights[rowStart + k] || 0;
        if (w > 0) {
          candidates.push({ k, w });
          if (w > maxW) maxW = w;
        }
      }
      if (maxW <= 0) return;
      candidates.sort((a, b) => b.w - a.w);
      const topK = candidates.slice(0, selectedHead === 'all' ? 6 : 16);
      for (const { k, w } of topK) {
        const rel = w / maxW;
        const x2 = (k / (T - 1)) * 960 + 20;
        const midX = (x1 + x2) * 0.5;
        const arcH = Math.min(185, 36 + Math.abs(x2 - x1) * 0.24 + rel * 70);
        paths.push({
          id: `mhsa-${h}-${k}`,
          d: `M ${x1.toFixed(1)} 210 Q ${midX.toFixed(1)} ${(210 - arcH).toFixed(1)} ${x2.toFixed(1)} 210`,
          color,
          opacity: Math.min(0.95, 0.28 + rel * 0.67),
          width: Math.min(3.2, 1.1 + rel * 2.0),
        });
      }
    });
    return paths;
  }, [activeBlock, activeEncoderFrame, selectedHead, telemetry.encoderFrames]);

  // Render real Conv1D activations strictly from loaded PyTorch telemetry JSON
  useEffect(() => {
    const canvas = convCanvasRef.current;
    if (!canvas || !activeBlock || activeBlock.conv1dActivations.length === 0) return;
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 1000;
    const height = canvas.clientHeight || 200;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);

    const midY = height * 0.5;
    const acts = activeBlock.conv1dActivations;
    const n = acts.length;
    let maxAbs = 1e-6;
    for (let i = 0; i < n; i++) {
      const a = Math.abs(acts[i]);
      if (a > maxAbs) maxAbs = a;
    }

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.2)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(12, midY);
    ctx.lineTo(width - 12, midY);
    ctx.stroke();

    const stepX = (width - 28) / Math.max(1, n - 1);
    for (let i = 0; i < n; i++) {
      const norm = Math.abs(acts[i]) / maxAbs;
      const barH = Math.max(2, norm * (height * 0.42));
      const x = 14 + i * stepX;
      ctx.strokeStyle = i === activeEncoderFrame ? '#DB2777' : '#2563EB';
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.moveTo(x, midY - barH);
      ctx.lineTo(x, midY + barH);
      ctx.stroke();
    }
  }, [activeBlock, activeEncoderFrame]);

  if (!activeBlock) {
    return (
      <div className="workspace-stage light-studio block-attention-stage">
        <input
          ref={fileInputRef}
          type="file"
          accept=".json,application/json"
          className="sr-only"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) void loadWavFile(f);
            e.target.value = '';
          }}
        />
        <div className="dark-empty-state">
          <div className="dark-empty-header">
            <h2>No Per-Block Layer Tensors Loaded</h2>
            <HelpTooltip
              title="Why is this tab empty?"
              body="The browser ONNX model (inherent.onnx) only exports the 13 intent-routing heads, not internal Conformer block activations. To inspect real MHSA attention weights, Depthwise Conv1D activations, and Macaron residual norms without any synthetic data, upload a JSON exported by src/inherent/models/telemetry.py."
              align="center"
            />
          </div>
          <p>
            <code>inherent.onnx</code> runs 13-head intent routing in the browser and does not expose
            intermediate per-block MHSA or Conv1D tensors. Upload a PyTorch{' '}
            <code>ConformerTelemetryExtractor</code> JSON file to inspect real layer activations.
          </p>
          <button
            type="button"
            className="empty-action-btn primary"
            onClick={() => fileInputRef.current?.click()}
          >
            <Upload size={14} />
            <span>Upload Telemetry JSON</span>
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="workspace-stage light-studio block-attention-stage">
      <div className="dark-panels-stack">
        <PlayheadScrubber
          progress={progress}
          onSeek={seekToProgress}
          leftInsetPx={16}
          rightInsetPx={16}
          frameLabel={`Block ${String(activeBlockIndex + 1).padStart(2, '0')} Playhead — Frame ${activeEncoderFrame}`}
        />

        <section className="dark-telemetry-panel mhsa-panel" aria-label="Global Multi-Head Self-Attention">
          <div className="dark-panel-header">
            <div className="lane-title-group">
              <h2 className="dark-panel-title">GLOBAL MULTI-HEAD SELF-ATTENTION (MHSA)</h2>
              <HelpTooltip
                title="Multi-Head Self-Attention"
                body="Arcs show real attention weights (> 0.05) from the active playhead frame to other encoder frames, extracted from your uploaded PyTorch telemetry JSON."
                align="left"
              />
            </div>
            <div className="head-filter-pills" role="group" aria-label="Block and Attention Head Filter">
              {telemetry.macaronBlocks.length > 1 && (
                <select
                  id="block-selector"
                  className="inline-block-select"
                  value={activeBlockIndex}
                  onChange={(e) => setActiveBlockIndex(Number(e.target.value))}
                  aria-label="Conformer Block Selector"
                >
                  {telemetry.macaronBlocks.map((blk, idx) => (
                    <option key={blk.blockIndex} value={idx}>
                      Block {String(blk.blockIndex + 1).padStart(2, '0')}
                    </option>
                  ))}
                </select>
              )}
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

          <svg className="mhsa-ribbons-svg" viewBox="0 0 1000 240" preserveAspectRatio="none">
            <line x1="20" y1="210" x2="980" y2="210" stroke="rgba(148,163,184,0.22)" strokeWidth="1" />
            {mhsaArcs.map((arc) => (
              <path
                key={arc.id}
                d={arc.d}
                fill="none"
                stroke={arc.color}
                strokeWidth={arc.width}
                strokeOpacity={arc.opacity}
                strokeLinecap="round"
              />
            ))}
          </svg>
        </section>

        <section className="dark-telemetry-panel conv1d-panel" aria-label="Local 1D Depthwise Convolution">
          <div className="dark-panel-header">
            <div className="lane-title-group">
              <h2 className="dark-panel-title">LOCAL 1D DEPTHWISE CONVOLUTION (K=31, GLU)</h2>
              <HelpTooltip
                title="Depthwise Conv1D Activations"
                body="Shows real per-frame Conv1D activation magnitudes extracted from the active Conformer block."
                align="left"
              />
            </div>
            <span className="dark-panel-meta mono-tabular">
              Block {String(activeBlockIndex + 1).padStart(2, '0')} · Frame #{activeEncoderFrame} · Val{' '}
              {(activeBlock.conv1dActivations[activeEncoderFrame] ?? 0).toFixed(3)}
            </span>
          </div>
          <div className="conv1d-canvas-wrap">
            <canvas ref={convCanvasRef} className="full-canvas" />
          </div>
        </section>
      </div>

      {showOverlays && (
        <aside className="floating-telemetry-card macaron-card" aria-label="Macaron Residual Flow">
          <div className="telemetry-card-header">
            <h2 className="telemetry-card-title">MACARON RESIDUAL FLOW</h2>
            <HelpTooltip
              title="Macaron Residual L2 Norms"
              body="Measured L2 norms of each sub-layer inside the selected Conformer block from your uploaded telemetry JSON."
              align="right"
            />
          </div>

          <div className="macaron-stack">
            {residualFlow.map((item, idx) => (
              <React.Fragment key={item.step}>
                <div className={`macaron-pill-row variant-${item.variant}`}>
                  <span className="macaron-step-label">{item.step}</span>
                  <div className="macaron-metrics mono-tabular">
                    <span className="metric-primary">{item.sharePct}</span>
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
