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
    }).sort((a, b) => {
      if (a.matched !== b.matched) return a.matched ? -1 : 1;
      return (b.score ?? -1) - (a.score ?? -1);
    });
  }, [telemetry.intentScores, onnxStatus.thresholds]);

  const intentPoints = telemetry.intentTimeline;
  const wordNodes = telemetry.wordLattice;
  const safeDuration = Math.max(0.5, duration);

  // Collision-free horizontal layout for Intent Lattice nodes
  const intentLayout = useMemo(() => {
    const count = intentPoints.length;
    const minPitch = 108;
    const padX = 58;
    const svgWidth = Math.max(880, padX * 2 + Math.max(0, count - 1) * minPitch + 32);
    const usableW = svgWidth - padX * 2 - 32;
    const xs: number[] = [];
    for (let i = 0; i < count; i++) {
      const timeX = padX + Math.min(1, intentPoints[i].timeSec / safeDuration) * usableW;
      const minX = i === 0 ? padX : xs[i - 1] + minPitch;
      xs.push(Math.max(timeX, minX));
    }
    const finalWidth = count > 0 ? Math.max(svgWidth, xs[count - 1] + 90) : 880;
    return { svgWidth: finalWidth, xs };
  }, [intentPoints, safeDuration]);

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

      {/* Full-Width Main Pane: Branching Timeline Lattice + Active-First 13-Head ONNX Grid */}
      <div className="ctc-left-pane ctc-full-width">
        <div className="output-panel-inner">
          {/* Branching Timeline Lattice Card (Intent Lattice | Word Lattice) */}
          <section className="signal-lane lattice-card" aria-label="Branching Timeline Lattice">
            <div className="lane-header">
              <div className="lane-title-group">
                <span className="lane-title">
                  {latticeMode === 'intent'
                    ? 'Intent-Routing Branch Lattice'
                    : 'Spoken Word Lattice'}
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
                    style={{ minWidth: `${intentLayout.svgWidth}px` }}
                    viewBox={`0 0 ${intentLayout.svgWidth} 172`}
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
                    <line x1="24" y1="52" x2={intentLayout.svgWidth - 24} y2="52" stroke="#E2E8F0" strokeWidth="2" />

                    {intentPoints.map((pt, idx) => {
                      const x = intentLayout.xs[idx];
                      const prevX = idx > 0 ? intentLayout.xs[idx - 1] : 24;
                      const thresh = onnxStatus.thresholds[pt.topHead] ?? 0.65;
                      const hit = pt.topScore >= thresh;
                      const label = compactHeadName(pt.topHead);
                      const altLabel = compactHeadName(pt.runnerUpHead);
                      const altX = Math.min(intentLayout.svgWidth - 50, x + 22);

                      return (
                        <g
                          key={`ipt-${pt.timeSec}-${idx}`}
                          className="lattice-node-group"
                          onClick={() => seekToProgress(pt.timeSec / safeDuration)}
                        >
                          {/* Primary forward transition */}
                          {idx > 0 && (
                            <line
                              x1={prevX + 48}
                              y1="52"
                              x2={Math.max(prevX + 50, x - 48)}
                              y2="52"
                              stroke={hit ? '#10B981' : '#4F46E5'}
                              strokeWidth="2"
                              markerEnd="url(#intentArrow)"
                            />
                          )}

                          {/* Competing runner-up downward branch */}
                          <path
                            d={`M ${x} 68 Q ${x + 10} 98 ${altX} 116`}
                            fill="none"
                            stroke="#94A3B8"
                            strokeWidth="1.4"
                            strokeDasharray="4 3"
                            markerEnd="url(#altArrow)"
                          />

                          {/* Primary winning intent pill */}
                          <rect
                            x={x - 48}
                            y="34"
                            width="96"
                            height="34"
                            rx="7"
                            fill={hit ? '#ECFDF5' : '#EEF2FF'}
                            stroke={hit ? '#10B981' : '#6366F1'}
                            strokeWidth="1.5"
                          />
                          <text x={x} y="49" textAnchor="middle" className="lattice-node-title">
                            {label.length > 13 ? `${label.slice(0, 12)}…` : label}
                          </text>
                          <text
                            x={x}
                            y="62"
                            textAnchor="middle"
                            className={`lattice-node-prob ${hit ? 'hit' : ''}`}
                          >
                            {pt.topScore.toFixed(2)} · {pt.timeSec.toFixed(1)}s
                          </text>

                          {/* Competing runner-up pill */}
                          <rect
                            x={altX - 44}
                            y="118"
                            width="88"
                            height="28"
                            rx="6"
                            fill="#F8FAFC"
                            stroke="#CBD5E1"
                            strokeWidth="1.1"
                          />
                          <text x={altX} y="131" textAnchor="middle" className="lattice-alt-title">
                            {altLabel.length > 12 ? `${altLabel.slice(0, 11)}…` : altLabel}
                          </text>
                          <text x={altX} y="142" textAnchor="middle" className="lattice-alt-prob">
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

          {/* 13-Head ONNX Intent Routing Output Grid + Inline Summary */}
          <div className="lane-header intents-grid-header">
            <div className="lane-title-group">
              <span className="lane-title">13-Head Intent Routing</span>
              <HelpTooltip
                title="Real Inherent ONNX Output"
                body="Active heads are ranked first, followed by remaining heads by score. Red ticks mark each head's activation threshold."
                align="left"
              />
              {hasAudio && (
                <span className="intents-matched-count mono-tabular">
                  {onnxStatus.matchedHeads.length} / 13 active
                </span>
              )}
            </div>
            <div className="intents-header-actions">
              <span className="lane-meta mono-tabular">
                {onnxStatus.provider.toUpperCase()} ·{' '}
                {onnxStatus.lastLatencyMs !== null ? `${onnxStatus.lastLatencyMs.toFixed(1)}ms` : 'idle'}
              </span>
              <button
                type="button"
                className="ctc-action-pill"
                disabled={!hasAudio}
                onClick={exportTelemetryJson}
              >
                Export JSON
              </button>
            </div>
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
                  className="empty-action-link"
                  onClick={() => fileInputRef.current?.click()}
                >
                  <Upload size={13} />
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
                    <span>t {row.threshold.toFixed(2)}</span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
