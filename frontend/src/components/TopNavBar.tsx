import React, { useRef, useState } from 'react';
import { Cpu, Mic, MicOff, MoreHorizontal, Search, Upload, X } from 'lucide-react';
import type { OnnxBackendPreference } from '../dsp/onnxRuntime';
import type { ConformerInspectorController } from '../hooks/useConformerInspector';
import { INHERENT_HEAD_ORDER, INSPECTOR_TABS } from '../types/conformer';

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
    toggleMicrophone,
    isMicActive,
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
        <span
          className="brand-mark"
          style={{ '--brand-accent': currentTabDef.accentColor } as React.CSSProperties}
          title="maceip/inherent Conformer ASR Inspector"
        >
          <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
            <rect x="2" y="2" width="6" height="6" rx="1.4" fill="var(--brand-accent)" />
            <rect x="8" y="8" width="6" height="6" rx="1.4" fill="var(--brand-accent)" opacity="0.72" />
            <circle cx="11" cy="5" r="2.2" fill="#34D399" />
          </svg>
        </span>

        <h1 className="top-nav-title" title={dynamicTitle}>
          {dynamicTitle}
        </h1>
      </div>

      <nav className="tab-segmented-switcher" aria-label="Conformer Inspector Views" role="tablist">
        {INSPECTOR_TABS.map((tab, idx) => {
          const isActive = tab.id === activeTab;
          return (
            <button
              key={tab.id}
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
              placeholder="Filter token or frame..."
              aria-label="Search tokens or frames"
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
          <button
            id="toggle-search-btn"
            type="button"
            className="nav-icon-btn"
            onClick={() => setSearchOpen(true)}
            title="Search BPE tokens or frame indices"
            aria-label="Search"
          >
            <Search size={14} />
          </button>
        )}

        <label className="block-selector-wrap" title="Select Macaron Conformer Block (01–16)">
          <select
            id="block-selector"
            className="block-selector"
            value={activeBlockIndex}
            onChange={(e) => setActiveBlockIndex(Number(e.target.value))}
            aria-label="Conformer Block Selector"
          >
            {Array.from({ length: 16 }, (_, idx) => (
              <option key={idx} value={idx}>
                Block {String(idx + 1).padStart(2, '0')}
              </option>
            ))}
          </select>
        </label>

        <input
          ref={fileInputRef}
          type="file"
          accept="audio/wav,audio/*,.json,application/json"
          className="sr-only"
          onChange={handleFileChange}
        />

        <button
          id="wav-upload-btn"
          type="button"
          className="nav-action-pill"
          onClick={() => fileInputRef.current?.click()}
          title="Load WAV audio or Python ConformerTelemetryExtractor JSON"
        >
          <Upload size={13} />
          <span>WAV</span>
        </button>

        <button
          id="live-mic-btn"
          type="button"
          className={`nav-action-pill ${isMicActive ? 'recording' : ''}`}
          onClick={() => void toggleMicrophone()}
          title={isMicActive ? 'Stop microphone capture' : 'Capture live microphone PCM & run ONNX'}
        >
          {isMicActive ? <MicOff size={13} /> : <Mic size={13} />}
          <span>{isMicActive ? 'Stop' : 'Mic'}</span>
        </button>

        <div className="nav-menu-wrap">
          <button
            id="onnx-runtime-pill"
            type="button"
            className={`nav-runtime-pill is-${runtimeClass}`}
            onClick={() => setMenuOpen((v) => !v)}
            aria-expanded={menuOpen}
            aria-label="ONNX Runtime Web backend and live 13-head intent scores"
            title="Inspect ONNX Runtime Web backend (WebGPU/WASM) and live 13 intent heads"
          >
            <Cpu size={12} />
            <span className="mono-tabular">{runtimeLabel}</span>
          </button>

          <button
            type="button"
            className="nav-icon-btn desktop-only-btn"
            onClick={() => setMenuOpen((v) => !v)}
            aria-label="Model metadata and options"
            title="Model telemetry & ONNX intent heads"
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
                  <span>Encoder Tensor</span>
                  <code>[1, {telemetry.encoderFrames}, {telemetry.dModel}]</code>
                </div>
                <div className="nav-popover-row">
                  <span>Inference Latency</span>
                  <code>
                    {onnxStatus.lastLatencyMs !== null
                      ? `${onnxStatus.lastLatencyMs.toFixed(1)}ms`
                      : `${telemetry.encoderLatencyMs.toFixed(1)}ms`}
                  </code>
                </div>
              </div>

              {onnxStatus.errorMessage && (
                <div className="nav-popover-note">{onnxStatus.errorMessage}</div>
              )}

              <div className="nav-popover-heads">
                <div className="nav-popover-heads-title">
                  <span>Live 13-Head ONNX Scores</span>
                  <span className="mono-tabular">{onnxStatus.matchedHeads.length} hit</span>
                </div>
                <div className="intent-scores-scroll">
                  {INHERENT_HEAD_ORDER.map((head) => {
                    const score = telemetry.intentScores[head] ?? 0;
                    const thresh = onnxStatus.thresholds[head] ?? 0.6;
                    const hit = score >= thresh;
                    return (
                      <div key={head} className={`intent-head-row ${hit ? 'hit' : ''}`}>
                        <div className="intent-head-top">
                          <span>{compactHeadName(head)}</span>
                          <span className="mono-tabular">
                            {score.toFixed(2)} / {thresh.toFixed(2)}
                          </span>
                        </div>
                        <div className="intent-head-bar">
                          <i style={{ width: `${Math.min(100, Math.max(0, score * 100))}%` }} />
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
