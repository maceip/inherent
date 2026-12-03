import React, { useMemo } from 'react';
import { ArrowRight } from 'lucide-react';
import type { ConformerInspectorController } from '../../hooks/useConformerInspector';
import { PlayheadScrubber } from '../PlayheadScrubber';

interface OutputCtcLatticeTabProps {
  inspector: ConformerInspectorController;
}

export const OutputCtcLatticeTab: React.FC<OutputCtcLatticeTabProps> = ({ inspector }) => {
  const {
    telemetry,
    activeEncoderFrame,
    progress,
    seekToProgress,
    seekToFrame,
    hideBlankBaseline,
    toggleHideBlank,
    beamWidth,
    cycleBeamWidth,
    selectedHypothesisId,
    setSelectedHypothesisId,
    mergeBpeTokens,
    splitBpeToken,
    exportTelemetryJson,
    searchQuery,
  } = inspector;

  // Split tokens into primary upper emerald pills (_You _can _see _the _orig inal) and lower lattice pills (_so _de sign _new)
  const primaryTokens = useMemo(
    () => telemetry.bpeLattice.filter((t) => t.tier === 'primary'),
    [telemetry.bpeLattice],
  );
  const secondaryTokens = useMemo(
    () => telemetry.bpeLattice.filter((t) => t.tier === 'secondary'),
    [telemetry.bpeLattice],
  );

  // Build visible CTC spike bars across the left canvas
  const spikeBars = useMemo(() => {
    const count = 64;
    const T = telemetry.encoderFrames;
    const bars: Array<{ idx: number; frame: number; prob: number; isSpike: boolean }> = [];
    for (let i = 0; i < count; i++) {
      const frame = Math.min(T - 1, Math.round((i / (count - 1)) * (T - 1)));
      const prob = telemetry.ctcPeakEmissions[frame] ?? 0.04;
      bars.push({
        idx: i,
        frame,
        prob,
        isSpike: prob > 0.24,
      });
    }
    return bars;
  }, [telemetry.ctcPeakEmissions, telemetry.encoderFrames]);

  // Visible beam hypotheses filtered by beamWidth & search query
  const visibleHypotheses = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const list = q
      ? telemetry.beamHypotheses.filter((h) => h.label.toLowerCase().includes(q))
      : telemetry.beamHypotheses;
    return list;
  }, [telemetry.beamHypotheses, searchQuery]);

  // Frame window indicator matching top-left "22-40 26" readout in Ref Image 2
  const windowStart = Math.max(0, activeEncoderFrame - 12);
  const windowEnd = Math.min(telemetry.encoderFrames, activeEncoderFrame + 14);

  return (
    <div className="workspace-stage light-studio ctc-lattice-stage">
      {/* Left 66% Main CTC Spikes & BPE Subword Lattice Canvas */}
      <div className="ctc-left-pane">
        <div className="ctc-canvas-body">
          {/* Continuous Vertical Red Playhead Scrubber */}
          <PlayheadScrubber
            progress={progress}
            onSeek={seekToProgress}
            leftInsetPx={12}
            rightInsetPx={12}
            frameLabel={`CTC Lattice Playhead — Frame ${activeEncoderFrame}`}
          />

          <div className="ctc-frame-counter mono-tabular">
            {String(windowStart).padStart(2, '0')}-{String(windowEnd).padStart(2, '0')}{' '}
            <span>{String(activeEncoderFrame).padStart(2, '0')}</span>
          </div>

          {/* Upper Row: Green-Tinted BPE Subword Pills (_You, _can, _see, _the, _orig, inal) */}
          <div className="ctc-primary-tokens-row" role="list" aria-label="Decoded BPE subword sequence">
            {primaryTokens.map((tok, idx) => {
              const slotStart = idx / Math.max(1, primaryTokens.length);
              const slotEnd = (idx + 1) / Math.max(1, primaryTokens.length);
              const isActive = progress >= slotStart && progress < slotEnd;
              return (
                <button
                  key={tok.id}
                  type="button"
                  role="listitem"
                  className={`bpe-green-pill ${isActive ? 'active' : ''}`}
                  onClick={() => seekToProgress((slotStart + slotEnd) / 2)}
                  title={`${tok.token} · Frames ${tok.startFrame}..${tok.endFrame} · p=${tok.confidence.toFixed(2)}`}
                >
                  {tok.token}
                </button>
              );
            })}
          </div>

          {/* Middle Row: Log-Softmax CTC Emission Spikes & <blk> Dotted Baseline */}
          <div className="ctc-spikes-section" aria-label="CTC log-softmax emission spikes">
            <span className="blk-axis-label mono-tabular">_blk&gt;</span>

            <div className="ctc-spikes-bars">
              {spikeBars.map((bar) => {
                if (hideBlankBaseline && !bar.isSpike) {
                  return <div key={bar.idx} className="ctc-spike-slot hidden-blank" />;
                }
                const heightPx = bar.isSpike
                  ? Math.max(14, Math.round(bar.prob * 72))
                  : bar.prob > 0.1
                    ? 10
                    : 4;
                return (
                  <button
                    key={bar.idx}
                    type="button"
                    className={`ctc-spike-slot ${bar.isSpike ? 'is-spike' : 'is-blank'}`}
                    onClick={() => seekToFrame(bar.frame)}
                    title={`Frame ${bar.frame} · P(emit)=${bar.prob.toFixed(2)} · P(<blk>)=${(1 - bar.prob).toFixed(2)}`}
                  >
                    <span
                      className={`ctc-spike-bar ${bar.isSpike ? 'emerald' : 'muted'}`}
                      style={{ height: `${heightPx}px` }}
                    />
                  </button>
                );
              })}
            </div>
          </div>

          {/* Lower Row: Interactive Periwinkle BPE Subword Lattice DAG (Ref Image 2) */}
          <div className="ctc-lattice-dag-section" aria-label="BPE Subword Beam Search Lattice">
            {/* Upper lattice token pills (_so, _de, sign, _new) */}
            <div className="lattice-upper-pills">
              {secondaryTokens.map((tok, i) => {
                const isActive =
                  activeEncoderFrame >= tok.startFrame && activeEncoderFrame <= tok.endFrame;
                return (
                  <button
                    key={tok.id}
                    type="button"
                    className={`bpe-indigo-pill ${isActive ? 'active' : ''}`}
                    style={{ left: `${12 + i * 20}%` }}
                    onClick={() => seekToFrame(tok.peakFrame)}
                    title={`${tok.token} · Beam conf ${tok.confidence.toFixed(2)}`}
                  >
                    {tok.token}
                  </button>
                );
              })}
            </div>

            {/* SVG Directed Acyclic Lattice Graph */}
            <svg
              className="lattice-dag-svg"
              viewBox="0 0 640 160"
              preserveAspectRatio="xMidYMid meet"
              aria-label="Directed beam search transitions"
            >
              <defs>
                <marker
                  id="indigoArrow"
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="6"
                  markerHeight="6"
                  orient="auto-start-reverse"
                >
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#4F46E5" />
                </marker>
                <marker
                  id="emeraldArrow"
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="5"
                  markerHeight="5"
                  orient="auto-start-reverse"
                >
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#10B981" />
                </marker>
              </defs>

              {/* Soft highlight beam ribbon behind active path */}
              <polygon
                points="118,62 178,62 214,132 162,132"
                fill="rgba(99, 102, 241, 0.08)"
              />

              {/* Horizontal Primary Beam Backbone */}
              <line
                x1="48"
                y1="62"
                x2="544"
                y2="62"
                stroke="#4F46E5"
                strokeWidth="2.2"
                markerEnd="url(#indigoArrow)"
              />

              {/* Upward emission transitions into _so, _de, sign, _new */}
              <line x1="48" y1="62" x2="108" y2="12" stroke="#4F46E5" strokeWidth="1.9" markerEnd="url(#indigoArrow)" />
              <line x1="158" y1="62" x2="218" y2="12" stroke="#4F46E5" strokeWidth="1.9" markerEnd="url(#indigoArrow)" />
              <line x1="274" y1="62" x2="334" y2="12" stroke="#4F46E5" strokeWidth="1.9" markerEnd="url(#indigoArrow)" />
              <line x1="398" y1="62" x2="458" y2="12" stroke="#4F46E5" strokeWidth="1.9" markerEnd="url(#indigoArrow)" />

              {/* Probability callout annotations (0.98, 0.94) */}
              <line x1="112" y1="62" x2="126" y2="34" stroke="#10B981" strokeWidth="1.2" />
              <text x="132" y="37" className="dag-prob-text">0.98</text>

              <line x1="210" y1="62" x2="226" y2="34" stroke="#10B981" strokeWidth="1.2" />
              <text x="232" y="37" className="dag-prob-text">0.94</text>

              {/* Competing Lower Beam Branches (visible when Beam >= 4) */}
              {beamWidth >= 4 && (
                <>
                  <line x1="48" y1="62" x2="76" y2="126" stroke="#4F46E5" strokeWidth="1.7" markerEnd="url(#indigoArrow)" />
                  <line x1="120" y1="62" x2="188" y2="126" stroke="#4F46E5" strokeWidth="1.7" markerEnd="url(#indigoArrow)" />
                  <line x1="344" y1="62" x2="418" y2="126" stroke="#4F46E5" strokeWidth="1.7" markerEnd="url(#indigoArrow)" />
                  <line x1="474" y1="62" x2="546" y2="126" stroke="#4F46E5" strokeWidth="1.7" markerEnd="url(#indigoArrow)" />

                  {/* Lower competing node boxes & token labels */}
                  <rect x="64" y="124" width="24" height="16" rx="4" fill="#4F46E5" />
                  <text x="108" y="138" className="dag-alt-label">ingl</text>

                  <rect x="180" y="124" width="32" height="16" rx="4" fill="#4F46E5" />
                  <text x="230" y="138" className="dag-alt-label">ioal</text>

                  <rect x="412" y="124" width="16" height="16" rx="4" fill="#6366F1" />
                  <text x="442" y="138" className="dag-alt-label">_new</text>
                </>
              )}

              {/* Extra Beam=8 pruning arc */}
              {beamWidth >= 8 && (
                <path
                  d="M 274 62 Q 330 120 412 132"
                  fill="none"
                  stroke="#818CF8"
                  strokeWidth="1.4"
                  strokeDasharray="4 3"
                  markerEnd="url(#indigoArrow)"
                />
              )}

              {/* Backbone Square State Nodes & Junction Dots */}
              {[48, 158, 274, 398, 554].map((x) => (
                <rect key={`sq-${x}`} x={x - 10} y={53} width={20} height={18} rx={4} fill="#4F46E5" />
              ))}
              {[104, 212, 344, 474].map((x) => (
                <circle key={`dot-${x}`} cx={x} cy={62} r={4.2} fill="#4F46E5" />
              ))}
            </svg>
          </div>
        </div>

        {/* Bottom Interactive Action Pill Bar (Ref Image 2) */}
        <footer className="ctc-bottom-actions" role="toolbar" aria-label="BPE and CTC Lattice Actions">
          <button
            id="btn-merge-bpe"
            type="button"
            className="ctc-action-pill"
            onClick={mergeBpeTokens}
          >
            + Merge BPE
          </button>
          <button
            id="btn-split-token"
            type="button"
            className="ctc-action-pill"
            onClick={splitBpeToken}
          >
            + Split Token
          </button>
          <button
            id="btn-hide-blk"
            type="button"
            className={`ctc-action-pill ${hideBlankBaseline ? 'active' : ''}`}
            onClick={toggleHideBlank}
          >
            {hideBlankBaseline ? '✓ Show <blk>' : '+ Hide <blk>'}
          </button>
          <button
            id="btn-beam-width"
            type="button"
            className="ctc-action-pill"
            onClick={cycleBeamWidth}
          >
            + Beam={beamWidth}
          </button>
          <button
            id="btn-export-ctc"
            type="button"
            className="ctc-action-pill"
            onClick={exportTelemetryJson}
          >
            + Export CTC
          </button>
        </footer>
      </div>

      {/* Right 34% Sidebar: Ranked Beam Hypotheses & Transition Table (Ref Image 2) */}
      <aside className="ctc-right-sidebar" aria-label="Ranked CTC Beam Hypotheses">
        <div className="beam-hypotheses-list" role="listbox" aria-label="Beam search paths">
          {visibleHypotheses.map((hyp, index) => {
            const isSelected = hyp.id === selectedHypothesisId;
            const isMintArrow = index === 0 || isSelected;
            return (
              <button
                key={hyp.id}
                type="button"
                role="option"
                aria-selected={isSelected}
                className={`beam-hyp-row ${isSelected ? 'selected' : ''}`}
                onClick={() => {
                  setSelectedHypothesisId(hyp.id);
                  seekToFrame(Math.round((hyp.frameStart + hyp.frameEnd) / 2));
                }}
              >
                <span className="beam-score mono-tabular">{hyp.score.toFixed(2)}</span>

                <span
                  className={`beam-transition-glyph ${isMintArrow ? 'emerald' : 'indigo'}`}
                  aria-hidden="true"
                >
                  {hyp.transitionType === 'merge' ? (
                    <span className="glyph-node-box" />
                  ) : null}
                  <ArrowRight size={15} strokeWidth={2.4} />
                </span>

                <span className="beam-label mono-tabular">{hyp.label}</span>
              </button>
            );
          })}
        </div>

        <footer className="sidebar-footer-bar">
          <button type="button" className="sidebar-footer-btn" onClick={mergeBpeTokens}>
            + Merge Token
          </button>
          <span className="sidebar-footer-sep">|</span>
          <button type="button" className="sidebar-footer-btn" onClick={cycleBeamWidth}>
            Beam={beamWidth}
          </button>
          <button type="button" className="sidebar-footer-btn" onClick={exportTelemetryJson}>
            Export CTC
          </button>
        </footer>
      </aside>
    </div>
  );
};
