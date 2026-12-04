import React, { useRef, useState } from 'react';
import { Cpu, Mic, MicOff, MoreHorizontal, Search, Trash2, Upload, X } from 'lucide-react';
import type { OnnxBackendPreference } from '../dsp/onnxRuntime';
import type { ConformerInspectorController } from '../hooks/useConformerInspector';
import { INHERENT_HEAD_ORDER, INSPECTOR_TABS } from '../types/conformer';
import { HelpTooltip } from './HelpTooltip';

interface TopNavBarProps {
  inspector: ConformerInspectorController;
}

function compactHeadName(head: string): string {
  if (head === 'isInteresting') return 'isInteresting (gate)';
  return head.replace(/^has/, '').replace(/Intent$/, '');
}

export const TopNavBar: React.FC<TopNavBarProps> = ({ inspector }) => {
  const {
    activeTab,
    setActiveTab,
    activeBlockIndex,
    setActiveBlockIndex,
    searchQuery,
    setSearchQuery,
    loadWavFile,
    clearAudio,
    hasAudio,
    presets,
    activePresetId,
    selectPreset,
    toggleMicrophone,
    isMicActive,
    micInputLevel,
    telemetry,
    onnxStatus,
    onnxPreference,
    setOnnxPreference,
  } = inspector;

  const [searchOpen, setSearchOpen] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const currentTabDef = INSPECTOR_TABS.find((t) => t.id === activeTab) ?? INSPECTOR_TABS[0];
  const dynamicTitle = currentTabDef.getTitle(activeBlockIndex);
  const blockCount = telemetry.macaronBlocks.length;

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      void loadWavFile(file);
    }
    e.target.value = '';
  };

  const runtimeLabel =
    onnxStatus.phase === 'loading'
      ? 'ORT...'
      : onnxStatus.provider === 'webgpu'
        ? 'WebGPU'
        : onnxStatus.provider === 'wasm'
          ? 'WASM'
          : 'DSP';

  const runtimeClass =
    onnxStatus.phase === 'loading'
      ? 'loading'
      : onnxStatus.provider === 'webgpu'
        ? 'webgpu'
        : onnxStatus.provider === 'wasm'
          ? 'wasm'
          : 'offline';

  return (
    <header className="top-nav-bar" role="banner">
      <div className="top-nav-left">
        <HelpTooltip
          title="Inherent Audio Inspector"
          body="Browser tool for recording or uploading audio, computing real 80-bin Log-Mel spectrograms, and running maceip/inherent ONNX intent inference locally."
          align="left"
        >
          <span
            className="brand-mark"
            style={{ '--brand-accent': currentTabDef.accentColor } as React.CSSProperties}
          >
            <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
              <rect x="2" y="2" width="6" height="6" rx="1.4" fill="var(--brand-accent)" />
              <rect x="8" y="8" width="6" height="6" rx="1.4" fill="var(--brand-accent)" opacity="0.72" />
              <circle cx="11" cy="5" r="2.2" fill="#34D399" />
            </svg>
          </span>
        </HelpTooltip>

        <h1 className="top-nav-title" title={dynamicTitle}>
          {dynamicTitle}
        </h1>
      </div>

      <nav className="tab-segmented-switcher" aria-label="Conformer Inspector Views" role="tablist">
        {INSPECTOR_TABS.map((tab, idx) => {
          const isActive = tab.id === activeTab;
          return (
            <HelpTooltip
              key={tab.id}
              title={`Tab ${idx + 1}: ${tab.shortLabel}`}
              body={tab.tooltip}
              align="center"
            >
              <button
                id={`tab-btn-${tab.id}`}
                type="button"
                role="tab"
                aria-selected={isActive}
                className={`tab-segment ${isActive ? 'active' : ''}`}
                onClick={() => setActiveTab(tab.id)}
              >
                <span className="tab-index">{idx + 1}</span>
                <span className="tab-label">{tab.shortLabel}</span>
              </button>
            </HelpTooltip>
          );
        })}
      </nav>

      <div className="top-nav-right">
        {searchOpen ? (
          <div className="nav-search-box">
            <Search size={13} className="nav-search-icon" />
            <input
              id="inspector-search-input"
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Filter head or token..."
              aria-label="Search intent heads or tokens"
              autoFocus
            />
            <button
              type="button"
              className="nav-icon-btn tiny"
              onClick={() => {
                setSearchQuery('');
                setSearchOpen(false);
              }}
              aria-label="Close search"
            >
              <X size={12} />
            </button>
          </div>
        ) : (
          <HelpTooltip
            title="Filter"
            body="Search intent heads in Tab 1/4 or loaded BPE tokens."
            align="right"
          >
            <button
              id="toggle-search-btn"
              type="button"
              className="nav-icon-btn"
              onClick={() => setSearchOpen(true)}
              aria-label="Search"
            >
              <Search size={14} />
            </button>
          </HelpTooltip>
        )}

        {presets.length > 0 && (
          <HelpTooltip
            title="Diagnostic Preset Captures"
            body="Select one of 4 real speech recordings engineered with physical DSP perturbations (chunk dropout, 3.2kHz low-pass, room reverb, glottal pause). Jumps straight to the target tab and failure frame."
            align="right"
          >
            <label className="block-selector-wrap">
              <select
                id="preset-selector"
                className="block-selector preset-selector"
                value={activePresetId ?? ''}
                onChange={(e) => selectPreset(e.target.value)}
                aria-label="Diagnostic Preset Captures"
              >
                <option value="">Custom / Mic</option>
                {presets.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.shortLabel}
                  </option>
                ))}
              </select>
            </label>
          </HelpTooltip>
        )}

        {blockCount > 0 && (
          <HelpTooltip
            title="Conformer Block Selector"
            body="Choose which extracted Macaron block from your uploaded PyTorch telemetry JSON to inspect."
            align="right"
          >
            <label className="block-selector-wrap">
              <select
                id="block-selector"
                className="block-selector"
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
            </label>
          </HelpTooltip>
        )}

        <input
          ref={fileInputRef}
          type="file"
          accept="audio/wav,audio/*,.json,application/json"
          className="sr-only"
          onChange={handleFileChange}
        />

        <HelpTooltip
          title="Upload WAV or Telemetry JSON"
          body="Load a WAV/MP3/M4A audio file to compute its real Log-Mel spectrogram and ONNX intent scores, or load a Python ConformerTelemetryExtractor JSON for per-block layer tensors."
          align="right"
        >
          <button
            id="wav-upload-btn"
            type="button"
            className="nav-action-pill"
            onClick={() => fileInputRef.current?.click()}
          >
            <Upload size={13} />
            <span>WAV / JSON</span>
          </button>
        </HelpTooltip>

        <HelpTooltip
          title={isMicActive ? 'Stop Recording' : 'Record Microphone'}
          body={
            isMicActive
              ? 'Click Stop to lock your recording, then press Play (Space) to hear it back and scrub the spectrogram.'
              : 'Click to record live audio from your microphone. Speak, then click Stop (or Play) to listen back and run ONNX inference.'
          }
          align="right"
        >
          <button
            id="live-mic-btn"
            type="button"
            className={`nav-action-pill ${isMicActive ? 'recording' : ''}`}
            onClick={() => void toggleMicrophone()}
          >
            {isMicActive ? <MicOff size={13} /> : <Mic size={13} />}
            <span>{isMicActive ? 'Stop' : 'Mic'}</span>
            {isMicActive && (
              <span className="mic-level-meter" aria-hidden="true">
                <i style={{ width: `${Math.round(micInputLevel * 100)}%` }} />
              </span>
            )}
          </button>
        </HelpTooltip>

        {hasAudio && !isMicActive && (
          <HelpTooltip
            title="Clear Audio"
            body="Clear the current recording or uploaded audio buffer and return to the empty state."
            align="right"
          >
            <button
              id="clear-audio-btn"
              type="button"
              className="nav-icon-btn"
              onClick={clearAudio}
              aria-label="Clear audio"
            >
              <Trash2 size={14} />
            </button>
          </HelpTooltip>
        )}

        <div className="nav-menu-wrap">
          <HelpTooltip
            title="ONNX Runtime Web"
            body="Click to switch between WebGPU and WASM execution providers and inspect the live 13-head ONNX model metadata."
            align="right"
          >
            <button
              id="onnx-runtime-pill"
              type="button"
              className={`nav-runtime-pill is-${runtimeClass}`}
              onClick={() => setMenuOpen((v) => !v)}
              aria-expanded={menuOpen}
              aria-label="ONNX Runtime Web backend and live 13-head intent scores"
            >
              <Cpu size={12} />
              <span className="mono-tabular">{runtimeLabel}</span>
            </button>
          </HelpTooltip>

          <button
            type="button"
            className="nav-icon-btn desktop-only-btn"
            onClick={() => setMenuOpen((v) => !v)}
            aria-label="Model metadata and options"
          >
            <MoreHorizontal size={15} />
          </button>

          {menuOpen && (
            <div className="nav-popover" role="dialog" aria-label="ONNX Runtime and Model Telemetry">
              <div className="nav-popover-head">
                <strong>maceip/inherent · ONNX</strong>
                <span className={`nav-popover-badge is-${runtimeClass}`}>
                  {onnxStatus.provider}
                </span>
              </div>

              <div className="nav-popover-backends" role="group" aria-label="ONNX Execution Backend">
                {(['auto', 'webgpu', 'wasm'] as OnnxBackendPreference[]).map((pref) => (
                  <button
                    key={pref}
                    type="button"
                    className={`backend-pref-btn ${onnxPreference === pref ? 'active' : ''}`}
                    disabled={pref === 'webgpu' && !onnxStatus.hasWebGpu}
                    onClick={() => setOnnxPreference(pref)}
                    title={
                      pref === 'webgpu' && !onnxStatus.hasWebGpu
                        ? 'WebGPU is not supported in this browser (WASM active)'
                        : `Prefer ${pref.toUpperCase()} backend`
                    }
                  >
                    {pref === 'auto' ? 'Auto' : pref === 'webgpu' ? 'WebGPU' : 'WASM'}
                  </button>
                ))}
              </div>

              <div className="nav-popover-meta">
                <div className="nav-popover-row">
                  <span>Model</span>
                  <code>{onnxStatus.modelVersion} ({onnxStatus.backbone})</code>
                </div>
                <div className="nav-popover-row">
                  <span>Source</span>
                  <code>{telemetry.sourceLabel}</code>
                </div>
                <div className="nav-popover-row">
                  <span>Inference Latency</span>
                  <code>
                    {onnxStatus.lastLatencyMs !== null
                      ? `${onnxStatus.lastLatencyMs.toFixed(1)}ms`
                      : '—'}
                  </code>
                </div>
              </div>

              {onnxStatus.errorMessage && (
                <div className="nav-popover-note">{onnxStatus.errorMessage}</div>
              )}

              <div className="nav-popover-heads">
                <div className="nav-popover-heads-title">
                  <span>Live 13-Head ONNX Scores</span>
                  <span className="mono-tabular">
                    {hasAudio ? `${onnxStatus.matchedHeads.length} hit` : 'awaiting audio'}
                  </span>
                </div>
                <div className="intent-scores-scroll">
                  {INHERENT_HEAD_ORDER.map((head) => {
                    const score = telemetry.intentScores[head];
                    const thresh = onnxStatus.thresholds[head] ?? 0.6;
                    const hasScore = typeof score === 'number';
                    const hit = hasScore && score >= thresh;
                    return (
                      <div key={head} className={`intent-head-row ${hit ? 'hit' : ''}`}>
                        <div className="intent-head-top">
                          <span>{compactHeadName(head)}</span>
                          <span className="mono-tabular">
                            {hasScore ? `${score.toFixed(2)} / ${thresh.toFixed(2)}` : `— / ${thresh.toFixed(2)}`}
                          </span>
                        </div>
                        <div className="intent-head-bar">
                          <i style={{ width: `${hasScore ? Math.min(100, Math.max(0, score * 100)) : 0}%` }} />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </header>
  );
};
