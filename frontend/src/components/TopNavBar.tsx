import React, { useRef, useState } from 'react';
import { Mic, MicOff, MoreHorizontal, Search, Upload, X } from 'lucide-react';
import type { ConformerInspectorController } from '../hooks/useConformerInspector';
import { INSPECTOR_TABS } from '../types/conformer';

interface TopNavBarProps {
  inspector: ConformerInspectorController;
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
          accept="audio/wav,audio/*"
          className="sr-only"
          onChange={handleFileChange}
        />

        <button
          id="wav-upload-btn"
          type="button"
          className="nav-action-pill"
          onClick={() => fileInputRef.current?.click()}
          title="Load local WAV audio into Conformer DSP pipeline"
        >
          <Upload size={13} />
          <span>WAV</span>
        </button>

        <button
          id="live-mic-btn"
          type="button"
          className={`nav-action-pill ${isMicActive ? 'recording' : ''}`}
          onClick={() => void toggleMicrophone()}
          title={isMicActive ? 'Stop microphone capture' : 'Capture live microphone PCM'}
        >
          {isMicActive ? <MicOff size={13} /> : <Mic size={13} />}
          <span>{isMicActive ? 'Stop' : 'Mic'}</span>
        </button>

        <div className="nav-menu-wrap">
          <button
            type="button"
            className="nav-icon-btn"
            onClick={() => setMenuOpen((v) => !v)}
            aria-label="Model metadata and options"
            title="Model info"
          >
            <MoreHorizontal size={15} />
          </button>

          {menuOpen && (
            <div className="nav-popover" role="dialog" aria-label="Model Telemetry Info">
              <div className="nav-popover-head">
                <strong>maceip/inherent</strong>
                <span className="nav-popover-badge">{telemetry.sourceMode}</span>
              </div>
              <div className="nav-popover-row">
                <span>Source</span>
                <code>{telemetry.sourceLabel}</code>
              </div>
              <div className="nav-popover-row">
                <span>Encoder Tensor</span>
                <code>[1, {telemetry.encoderFrames}, {telemetry.dModel}]</code>
              </div>
              <div className="nav-popover-row">
                <span>Mel Frontend</span>
                <code>[{telemetry.melFrames}, {telemetry.melBins}] @ 16kHz</code>
              </div>
              <div className="nav-popover-row">
                <span>Gate (isInteresting)</span>
                <code>{(telemetry.intentScores.isInteresting ?? 0.84).toFixed(2)}</code>
              </div>
              <div className="nav-popover-row">
                <span>Encoder Latency</span>
                <code>{telemetry.encoderLatencyMs.toFixed(1)}ms</code>
              </div>
            </div>
          )}
        </div>
      </div>
    </header>
  );
};
