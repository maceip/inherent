import React, { useMemo, useState } from 'react';
import { Mic, Sparkles, Upload } from 'lucide-react';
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
    currentTime,
    duration,
    progress,
    seekToProgress,
    exportTelemetryJson,
    toggleMicrophone,
    isMicActive,
    loadWavFile,
    runWhisperTranscription,
    isWhisperRunning,
    whisperStatus,
  } = inspector;

  const [latticeMode, setLatticeMode] = useState<'intent' | 'word'>('intent');
  const fileInputRef = React.useRef<HTMLInputElement | null>(null);

  const headRows = useMemo(() => {
    return INHERENT_HEAD_ORDER.map((head) => {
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
  }, [telemetry.intentScores, onnxStatus.thresholds]);

  const intentPoints = telemetry.intentTimeline;
  const wordNodes = telemetry.wordLattice;
  const safeDuration = Math.max(0.5, duration);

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

      {/* Left / Main Pane: Dual Branching Timeline Lattice + 13-Head ONNX Grid */}
      <div className="ctc-left-pane">
        <div className="output-panel-inner">
          {/* Branching Timeline Lattice Card (Intent Lattice | Word Lattice) */}
          <section className="signal-lane lattice-card" aria-label="Branching Timeline Lattice">
            <div className="lane-header">
              <div className="lane-title-group">
                <span className="lane-title">
                  {latticeMode === 'intent'
                    ? 'Live Intent-Routing Branch Lattice'
                    : 'Spoken Word Branch Lattice (ASR)'}
                </span>
                <HelpTooltip
                  title={latticeMode === 'intent' ? 'Real Intent-Routing Lattice' : 'Real Word Lattice'}
                  body={
                    latticeMode === 'intent'
                      ? 'Plots the #1 winning intent head (top path) and #2 competing runner-up branch (bottom dashed path) computed live by inherent.onnx as the audio plays.'
                      : 'Captures real spoken words and competing alternatives via Web Speech API during Mic recording, or runs real Whisper Tiny ONNX on any preset/WAV.'
                  }
                  align="left"
                />
              </div>

              <div className="lattice-mode-controls">
                <div className="lattice-mode-seg" role="tablist" aria-label="Lattice View Mode">
                  <button
                    id="lattice-mode-intent"
                    type="button"
                    role="tab"
                    aria-selected={latticeMode === 'intent'}
                    className={latticeMode === 'intent' ? 'active' : ''}
                    onClick={() => setLatticeMode('intent')}
                  >
                    Intent Lattice
                  </button>
                  <button
                    id="lattice-mode-word"
                    type="button"
                    role="tab"
                    aria-selected={latticeMode === 'word'}
                    className={latticeMode === 'word' ? 'active' : ''}
                    onClick={() => setLatticeMode('word')}
                  >
                    Word Lattice
                  </button>
                </div>

                {latticeMode === 'word' && hasAudio && (
                  <button
                    id="run-whisper-btn"
                    type="button"
                    className="whisper-run-btn"
                    disabled={isWhisperRunning}
                    onClick={() => void runWhisperTranscription()}
                  >
                    <Sparkles size={12} />
                    <span>{isWhisperRunning ? 'Transcribing...' : 'Run Whisper ASR'}</span>
                  </button>
                )}
              </div>
            </div>

            {latticeMode === 'word' && whisperStatus && (
              <div className="whisper-status-line mono-tabular">{whisperStatus}</div>
            )}

            <div className="branch-lattice-viewport">
              {hasAudio && (
                <PlayheadScrubber
                  progress={progress}
                  onSeek={seekToProgress}
                  leftInsetPx={12}
                  rightInsetPx={12}
                  frameLabel={`Lattice Playhead — ${currentTime.toFixed(2)}s`}
                />
              )}

              {latticeMode === 'intent' ? (
                intentPoints.length === 0 ? (
                  <div className="lattice-empty-msg">
                    Press <strong>Play</strong> (or record with <strong>Mic</strong>) to watch real{' '}
                    <code>inherent.onnx</code> intent heads branch and compete over time.
                  </div>
                ) : (
                  <svg
                    className="branch-lattice-svg"
                    viewBox="0 0 880 176"
                    preserveAspectRatio="xMidYMid meet"
                    aria-label="Live ONNX intent branching lattice"
                  >
                    <defs>
                      <marker id="intentArrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                        <path d="M 0 1 L 10 5 L 0 9 z" fill="#4F46E5" />
                      </marker>
                      <marker id="altArrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
                        <path d="M 0 1 L 10 5 L 0 9 z" fill="#94A3B8" />
                      </marker>
                    </defs>

                    {/* Primary Backbone Line */}
                    <line x1="30" y1="54" x2="850" y2="54" stroke="#E2E8F0" strokeWidth="2" />

                    {intentPoints.map((pt, idx) => {
                      const x = 44 + Math.min(1, pt.timeSec / safeDuration) * 784;
                      const prevX =
                        idx > 0
                          ? 44 + Math.min(1, intentPoints[idx - 1].timeSec / safeDuration) * 784
                          : 30;
                      const thresh = onnxStatus.thresholds[pt.topHead] ?? 0.65;
                      const hit = pt.topScore >= thresh;
                      const label = compactHeadName(pt.topHead);
                      const altLabel = compactHeadName(pt.runnerUpHead);
                      const altX = Math.min(832, x + 28);

                      return (
                        <g
                          key={`ipt-${pt.timeSec}-${idx}`}
                          className="lattice-node-group"
                          onClick={() => seekToProgress(pt.timeSec / safeDuration)}
                        >
                          {/* Primary forward transition */}
                          {idx > 0 && (
                            <line
                              x1={prevX + 18}
                              y1="54"
                              x2={Math.max(prevX + 20, x - 18)}
                              y2="54"
                              stroke={hit ? '#10B981' : '#4F46E5'}
                              strokeWidth="2.2"
                              markerEnd="url(#intentArrow)"
                            />
                          )}

                          {/* Competing runner-up downward branch */}
                          <path
                            d={`M ${x} 66 Q ${x + 12} 102 ${altX} 120`}
                            fill="none"
                            stroke="#94A3B8"
                            strokeWidth="1.5"
                            strokeDasharray="4 3"
                            markerEnd="url(#altArrow)"
                          />

                          {/* Primary winning intent pill */}
                          <rect
                            x={x - 42}
                            y="36"
                            width="84"
                            height="32"
                            rx="8"
                            fill={hit ? '#ECFDF5' : '#EEF2FF'}
                            stroke={hit ? '#10B981' : '#6366F1'}
                            strokeWidth="1.6"
                          />
                          <text x={x} y="50" textAnchor="middle" className="lattice-node-title">
                            {label.slice(0, 11)}
                          </text>
                          <text
                            x={x}
                            y="63"
                            textAnchor="middle"
                            className={`lattice-node-prob ${hit ? 'hit' : ''}`}
                          >
                            {pt.topScore.toFixed(2)} · {pt.timeSec.toFixed(1)}s
                          </text>

                          {/* Competing runner-up pill */}
                          <rect
                            x={altX - 38}
                            y="122"
                            width="76"
                            height="28"
                            rx="7"
                            fill="#F8FAFC"
                            stroke="#CBD5E1"
                            strokeWidth="1.2"
                          />
                          <text x={altX} y="134" textAnchor="middle" className="lattice-alt-title">
                            {altLabel.slice(0, 10)}
                          </text>
                          <text x={altX} y="145" textAnchor="middle" className="lattice-alt-prob">
                            {pt.runnerUpScore.toFixed(2)}
                          </text>
                        </g>
                      );
                    })}
                  </svg>
                )
              ) : wordNodes.length === 0 ? (
                <div className="lattice-empty-msg">
                  Record with <strong>Mic</strong> for live Web Speech words + competing branches, or click{' '}
                  <strong>Run Whisper ASR</strong> above to transcribe the loaded WAV in-browser.
                </div>
              ) : (
                <svg
                  className="branch-lattice-svg"
                  viewBox="0 0 880 176"
                  preserveAspectRatio="xMidYMid meet"
                  aria-label="Spoken word branching lattice"
                >
                  <defs>
                    <marker id="wordArrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                      <path d="M 0 1 L 10 5 L 0 9 z" fill="#10B981" />
                    </marker>
                  </defs>
                  <line x1="24" y1="56" x2="856" y2="56" stroke="#E2E8F0" strokeWidth="2" />

                  {wordNodes.slice(0, 12).map((wn, idx, arr) => {
                    const x = 48 + (idx / Math.max(1, arr.length - 1)) * 784;
                    const prevX = idx > 0 ? 48 + ((idx - 1) / Math.max(1, arr.length - 1)) * 784 : 24;
                    const isCurrent = currentTime >= wn.startSec && currentTime <= wn.endSec;
                    const alt = wn.alternatives[0];

                    return (
                      <g
                        key={wn.id}
                        className="lattice-node-group"
                        onClick={() => seekToProgress(wn.startSec / safeDuration)}
                      >
                        {idx > 0 && (
                          <line
                            x1={prevX + 26}
                            y1="56"
                            x2={Math.max(prevX + 28, x - 26)}
                            y2="56"
                            stroke="#10B981"
                            strokeWidth="1.8"
                            markerEnd="url(#wordArrow)"
                          />
                        )}

                        <rect
                          x={x - 32}
                          y="38"
                          width="64"
                          height="34"
                          rx="8"
                          fill={isCurrent ? '#D1FAE5' : '#ECFDF5'}
                          stroke={isCurrent ? '#059669' : '#34D399'}
                          strokeWidth={isCurrent ? '2' : '1.4'}
                        />
                        <text x={x} y="53" textAnchor="middle" className="lattice-node-title">
                          {wn.word.slice(0, 9)}
                        </text>
                        <text x={x} y="66" textAnchor="middle" className="lattice-node-prob hit">
                          {wn.startSec.toFixed(1)}s
                        </text>

                        {alt && (
                          <>
                            <path
                              d={`M ${x} 72 Q ${x + 8} 102 ${x + 14} 120`}
                              fill="none"
                              stroke="#6366F1"
                              strokeWidth="1.4"
                              strokeDasharray="3 3"
                            />
                            <rect
                              x={x - 16}
                              y="122"
                              width="60"
                              height="26"
                              rx="6"
                              fill="#EEF2FF"
                              stroke="#818CF8"
                              strokeWidth="1.1"
                            />
                            <text x={x + 14} y="138" textAnchor="middle" className="lattice-alt-title">
                              {alt.word.slice(0, 8)} ({alt.confidence.toFixed(2)})
                            </text>
                          </>
                        )}
                      </g>
                    );
                  })}
                </svg>
              )}
            </div>
          </section>

          {/* 13-Head ONNX Intent Routing Output Grid */}
          <div className="lane-header" style={{ marginTop: 14 }}>
            <div className="lane-title-group">
              <span className="lane-title">ONNX 13-Head Intent Routing Output</span>
              <HelpTooltip
                title="Real Inherent ONNX Output"
                body="Live sigmoid probabilities from inherent.onnx compared against each head's activation threshold."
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
              <h3>No Audio Loaded</h3>
              <p>Record with your mic or upload a WAV file to run live 13-head ONNX inference.</p>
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
                  <span>Upload WAV</span>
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
        </div>
      </div>

      {/* Right Sidebar: Inference Summary */}
      <aside className="ctc-right-sidebar" aria-label="Inference Summary">
        <div className="ctc-sidebar-header">
          <h2 className="ctc-sidebar-title">INFERENCE SUMMARY</h2>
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
            <span>Intent Snapshots</span>
            <code className="mono-tabular">{intentPoints.length} frames</code>
          </div>
          <div className="summary-meta-row">
            <span>ASR Words</span>
            <code className="mono-tabular">{wordNodes.length} words</code>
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
