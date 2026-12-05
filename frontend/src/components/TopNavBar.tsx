import React, { useRef } from 'react';
import { Home, Upload } from 'lucide-react';
import type { ConformerInspectorController } from '../hooks/useConformerInspector';
import { INSPECTOR_TABS } from '../types/conformer';

interface TopNavBarProps {
  inspector: ConformerInspectorController;
}

export const TopNavBar: React.FC<TopNavBarProps> = ({ inspector }) => {
  const {
    appMode,
    returnToWelcome,
    activeTab,
    setActiveTab,
    activeBlockIndex,
    loadWavFile,
  } = inspector;

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const isWelcome = appMode === 'welcome';
  const currentTabDef = INSPECTOR_TABS.find((t) => t.id === activeTab) ?? INSPECTOR_TABS[0];
  const dynamicTitle = isWelcome ? 'Inherent — Conformer Audio Inspector' : currentTabDef.getTitle(activeBlockIndex);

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
        <button
          type="button"
          className="brand-home-btn"
          onClick={returnToWelcome}
          aria-label="Return to mode selector"
        >
          <span
            className="brand-mark"
            style={{ '--brand-accent': currentTabDef.accentColor } as React.CSSProperties}
            aria-hidden="true"
          >
            <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
              <rect x="2" y="2" width="6" height="6" rx="1.4" fill="var(--brand-accent)" />
              <rect x="8" y="8" width="6" height="6" rx="1.4" fill="var(--brand-accent)" opacity="0.72" />
              <circle cx="11" cy="5" r="2.2" fill="#34D399" />
            </svg>
          </span>
          <h1 className="top-nav-title" title={dynamicTitle}>
            <span className="title-full">{dynamicTitle}</span>
            <span className="title-compact">Inherent</span>
          </h1>
        </button>
      </div>

      {!isWelcome && (
        <nav className="tab-segmented-switcher" aria-label="Inspector Views" role="tablist">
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
      )}

      <div className="top-nav-right">
        {!isWelcome && (
          <button
            type="button"
            className="nav-action-pill"
            onClick={returnToWelcome}
            aria-label="Modes Home"
          >
            <Home size={13} />
            <span>Modes</span>
          </button>
        )}

        <input
          ref={fileInputRef}
          type="file"
          accept="audio/wav,audio/*,.json,application/json"
          className="sr-only"
          onChange={handleFileChange}
        />

        {!isWelcome && (
          <button
            id="wav-upload-btn"
            type="button"
            className="nav-action-pill"
            onClick={() => fileInputRef.current?.click()}
            aria-label="Upload WAV or JSON"
          >
            <Upload size={13} />
            <span>WAV</span>
          </button>
        )}
      </div>
    </header>
  );
};
