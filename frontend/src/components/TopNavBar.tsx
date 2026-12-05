import React, { useRef, useState } from 'react';
import { PanelLeft, Upload } from 'lucide-react';
import type { ConformerInspectorController } from '../hooks/useConformerInspector';
import { INSPECTOR_TABS } from '../types/conformer';
import { ModePickerWindow } from './WelcomeScreen';

interface TopNavBarProps {
  inspector: ConformerInspectorController;
}

export const TopNavBar: React.FC<TopNavBarProps> = ({ inspector }) => {
  const {
    appMode,
    activeTab,
    setActiveTab,
    activeBlockIndex,
    loadWavFile,
  } = inspector;

  const [modeWindowOpen, setModeWindowOpen] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const isWelcome = appMode === 'welcome';
  const currentTabDef = INSPECTOR_TABS.find((t) => t.id === activeTab) ?? INSPECTOR_TABS[0];
  const dynamicTitle = isWelcome
    ? 'Inherent — On-Device Audio Intent Router'
    : currentTabDef.getTitle(activeBlockIndex);

  const modeButtonLabel =
    appMode === 'demo' ? 'Demo' : appMode === 'debug' ? 'Debugger' : 'Model Lab';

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
        {!isWelcome && (
          <div className="mode-switcher-wrap">
            <button
              id="top-mode-switcher-btn"
              type="button"
              className={`nav-action-pill mode-trigger-btn ${modeWindowOpen ? 'active' : ''}`}
              onClick={() => setModeWindowOpen((v) => !v)}
              aria-expanded={modeWindowOpen}
              aria-label="Open mode switcher window"
            >
              <PanelLeft size={13} />
              <span>{modeButtonLabel}</span>
            </button>

            {modeWindowOpen && (
              <>
                <div
                  className="mode-popover-backdrop"
                  onClick={() => setModeWindowOpen(false)}
                  aria-hidden="true"
                />
                <div className="mode-floating-popover">
                  <ModePickerWindow
                    inspector={inspector}
                    variant="popover"
                    onSelectDone={() => setModeWindowOpen(false)}
                  />
                </div>
              </>
            )}
          </div>
        )}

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
