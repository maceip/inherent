import React, { useMemo } from 'react';
import { Mic, Upload } from 'lucide-react';
import type { ConformerInspectorController } from '../../hooks/useConformerInspector';
import { INHERENT_HEAD_ORDER } from '../../types/conformer';
import { HelpTooltip } from '../HelpTooltip';
import { PlayheadScrubber } from '../PlayheadScrubber';

interface OutputCtcLatticeTabProps {
  inspector: ConformerInspectorController;
}

function compactHeadName(head: string): string {
  if (head === 'isInteresting') return 'isInteresting (gate)';
  return head.replace(/^has/, '').replace(/Intent$/, '');
}

export const OutputCtcLatticeTab: React.FC<OutputCtcLatticeTabProps> = ({ inspector }) => {
  const {
    hasAudio,
    telemetry,
    onnxStatus,
    activeEncoderFrame,
    progress,
    seekToProgress,
    seekToFrame,
    hideBlankBaseline,
    toggleHideBlank,
    mergeBpeTokens,
    splitBpeToken,
    exportTelemetryJson,
    searchQuery,
    toggleMicrophone,
    isMicActive,
    loadWavFile,
  } = inspector;

  const fileInputRef = React.useRef<HTMLInputElement | null>(null);
  const queryLower = searchQuery.trim().toLowerCase();

  const headRows = useMemo(() => {
    return INHERENT_HEAD_ORDER.filter((head) =>
      queryLower ? head.toLowerCase().includes(queryLower) : true,
    ).map((head) => {
      const score = telemetry.intentScores[head];
      const threshold = onnxStatus.thresholds[head] ?? 0.6;
      const hasScore = typeof score === 'number';
      return {
        head,
        label: compactHeadName(head),
        score: hasScore ? score : null,
        threshold,
        matched: hasScore && score >= threshold,
      };
    });
  }, [telemetry.intentScores, onnxStatus.thresholds, queryLower]);

  const hasCtcLattice = telemetry.bpeLattice.length > 0 || telemetry.ctcPeakEmissions.length > 0;

  return (
    <div className="workspace-stage light-studio ctc-lattice-stage">
      <input
        ref={fileInputRef}
        type="file"
        accept="audio/wav,audio/*,.json,application/json"
        className="sr-only"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void loadWavFile(f);
          e.target.value = '';
        }}
      />

      {/* Left / Main Pane: REAL 13-Head ONNX Intent Routing Output */}
      <div className="ctc-left-pane">
        <div className="output-panel-inner">
          <div className="lane-header">
            <div className="lane-title-group">
              <span className="lane-title">ONNX 13-Head Intent Routing Output</span>
              <HelpTooltip
                title="Real Inherent ONNX Output"
                body="Shows the actual sigmoid probabilities produced by inherent.onnx on your recorded or uploaded audio compared against each head's activation threshold."
                align="left"
              />
            </div>
            <span className="lane-meta mono-tabular">
              {onnxStatus.provider.toUpperCase()} ·{' '}
              {onnxStatus.lastLatencyMs !== null ? `${onnxStatus.lastLatencyMs.toFixed(1)}ms` : 'idle'}
            </span>
          </div>

          {!hasAudio ? (
            <div className="output-empty-card">
              <h3>No Audio Analyzed Yet</h3>
              <p>
                Record speech with your microphone or upload a WAV file to run{' '}
                <code>inherent.onnx</code> locally and view real 13-head intent scores.
              </p>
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
                  onClick={() => fileInputRef.current?.click()}
                >
                  <Upload size={14} />
                  <span>Upload WAV / JSON</span>
                </button>
              </div>
            </div>
          ) : (
            <div className="output-heads-grid">
              {headRows.map((row) => (
                <div key={row.head} className={`output-head-card ${row.matched ? 'matched' : ''}`}>
                  <div className="output-head-header">
                    <span className="output-head-name">{row.label}</span>
                    <span className="output-head-score mono-tabular">
                      {row.score !== null ? row.score.toFixed(3) : '—'}
                    </span>
                  </div>
                  <div className="output-head-bar-wrap">
                    <div
                      className="output-head-bar-fill"
                      style={{
                        width: `${row.score !== null ? Math.min(100, Math.max(0, row.score * 100)) : 0}%`,
                      }}
                    />
                    <span
                      className="output-head-thresh-tick"
                      style={{ left: `${Math.min(100, Math.max(0, row.threshold * 100))}%` }}
                      title={`Threshold ${row.threshold.toFixed(2)}`}
                    />
                  </div>
                  <div className="output-head-foot mono-tabular">
                    <span>thresh {row.threshold.toFixed(2)}</span>
                    <span>{row.matched ? 'ACTIVE' : 'below'}</span>
                  </div>
                </div>
              ))}
            </div>
          )}

          {/* Optional Real CTC / BPE Lattice ONLY when uploaded from PyTorch telemetry JSON */}
          {hasCtcLattice && (
            <div className="ctc-canvas-body" style={{ marginTop: 14 }}>
              <PlayheadScrubber
                progress={progress}
                onSeek={seekToProgress}
                leftInsetPx={12}
                rightInsetPx={12}
                frameLabel={`CTC Lattice Playhead — Frame ${activeEncoderFrame}`}
              />
              <div className="ctc-primary-tokens-row" role="list" aria-label="Loaded BPE subword tokens">
                {telemetry.bpeLattice.map((tok) => {
                  const isActive =
                    activeEncoderFrame >= tok.startFrame && activeEncoderFrame <= tok.endFrame;
                  return (
                    <button
                      key={tok.id}
                      type="button"
                      role="listitem"
                      className={`bpe-green-pill ${isActive ? 'active' : ''}`}
                      onClick={() => seekToFrame(tok.peakFrame)}
                      title={`${tok.token} · Frames ${tok.startFrame}..${tok.endFrame} · p=${tok.confidence.toFixed(2)}`}
                    >
                      {tok.token}
                    </button>
                  );
                })}
              </div>
              <div className="ctc-bottom-actions">
                <button type="button" className="ctc-action-pill" onClick={mergeBpeTokens}>
                  Merge BPE
                </button>
                <button type="button" className="ctc-action-pill" onClick={splitBpeToken}>
                  Split BPE
                </button>
                <button
                  type="button"
                  className={`ctc-action-pill ${hideBlankBaseline ? 'active' : ''}`}
                  onClick={toggleHideBlank}
                >
                  {hideBlankBaseline ? 'Show Blank' : 'Hide Blank'}
                </button>
                <button type="button" className="ctc-action-pill" onClick={exportTelemetryJson}>
                  Export JSON
                </button>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Right Sidebar: Model Summary & Telemetry JSON Info */}
      <aside className="ctc-right-sidebar" aria-label="Inference Summary">
        <div className="ctc-sidebar-header">
          <div className="lane-title-group">
            <h2 className="ctc-sidebar-title">INFERENCE SUMMARY</h2>
            <HelpTooltip
              title="Model & Audio Summary"
              body="Displays the active audio source, ONNX execution provider, matched intent heads, and export button."
              align="right"
            />
          </div>
          <span className="ctc-sidebar-sub mono-tabular">
            {hasAudio ? `${onnxStatus.matchedHeads.length} / 13` : '0 / 13'}
          </span>
        </div>

        <div className="summary-meta-list">
          <div className="summary-meta-row">
            <span>Audio Source</span>
            <code className="mono-tabular">{telemetry.sourceLabel}</code>
          </div>
          <div className="summary-meta-row">
            <span>Duration</span>
            <code className="mono-tabular">
              {hasAudio ? `${telemetry.bufferDurationSec.toFixed(2)}s` : '0.00s'}
            </code>
          </div>
          <div className="summary-meta-row">
            <span>ONNX Provider</span>
            <code className="mono-tabular">{onnxStatus.provider}</code>
          </div>
          <div className="summary-meta-row">
            <span>Model Backbone</span>
            <code className="mono-tabular">{onnxStatus.backbone}</code>
          </div>
          <div className="summary-meta-row">
            <span>CTC / BPE Tokens</span>
            <code className="mono-tabular">
              {telemetry.bpeLattice.length > 0
                ? `${telemetry.bpeLattice.length} loaded`
                : 'Not in ONNX output'}
            </code>
          </div>
        </div>

        <div className="summary-actions">
          <button
            type="button"
            className="ctc-action-pill"
            disabled={!hasAudio}
            onClick={exportTelemetryJson}
          >
            Export Telemetry JSON
          </button>
        </div>
      </aside>
    </div>
  );
};
