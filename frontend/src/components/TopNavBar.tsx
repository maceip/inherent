import React, { useRef } from 'react';
import { Cpu, Upload } from 'lucide-react';
import type { OnnxBackendPreference } from '../dsp/onnxRuntime';
import type { ConformerInspectorController } from '../hooks/useConformerInspector';
import { INSPECTOR_TABS } from '../types/conformer';
import { HelpTooltip } from './HelpTooltip';

interface TopNavBarProps {
  inspector: ConformerInspectorController;
}

export const TopNavBar: React.FC<TopNavBarProps> = ({ inspector }) => {
  const {
    activeTab,
    setActiveTab,
    activeBlockIndex,
    loadWavFile,
    presets,
    activePresetId,
    selectPreset,
    onnxStatus,
    onnxPreference,
    setOnnxPreference,
  } = inspector;

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const cycleOnnxPreference = () => {
    const order: OnnxBackendPreference[] = onnxStatus.hasWebGpu
      ? ['auto', 'webgpu', 'wasm']
      : ['auto', 'wasm'];
    const idx = order.indexOf(onnxPreference);
    setOnnxPreference(order[(idx + 1) % order.length]);
  };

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
      ? 'LOADING'
      : onnxPreference === 'auto'
        ? 'AUTO'
        : onnxPreference === 'webgpu'
          ? 'WebGPU'
          : 'WASM';

  const runtimeClass =
    onnxStatus.phase === 'loading'
      ? 'loading'
      : onnxPreference === 'auto'
        ? 'auto'
        : onnxPreference === 'webgpu'
          ? 'webgpu'
          : 'wasm';

  return (
    <header className="top-nav-bar" role="banner">
      <div className="top-nav-left">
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

      <div className="top-nav-right">
        {presets.length > 0 && (
          <label className="block-selector-wrap">
            <select
              id="preset-selector"
              className="block-selector preset-selector"
              value={activePresetId ?? ''}
              onChange={(e) => selectPreset(e.target.value)}
              aria-label="Audio sample preset"
            >
              <option value="">Mic / Custom</option>
              {presets.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.shortLabel}
                </option>
              ))}
            </select>
          </label>
        )}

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
          aria-label="Upload WAV or JSON"
        >
          <Upload size={13} />
          <span>WAV</span>
        </button>

        {/* Desktop-only glossy TE Engine Keycap: click directly cycles AUTO -> WebGPU -> WASM */}
        <div className="nav-menu-wrap desktop-only-engine">
          <HelpTooltip
            title={`ONNX Engine: ${runtimeLabel}`}
            body={`Active provider: ${onnxStatus.provider.toUpperCase()}. Click to cycle AUTO → WebGPU → WASM.`}
            align="right"
          >
            <button
              id="onnx-runtime-pill"
              type="button"
              className={`nav-runtime-pill te-keycap is-${runtimeClass}`}
              onClick={cycleOnnxPreference}
              aria-label={`ONNX Runtime backend: ${runtimeLabel} (click to switch)`}
            >
              <Cpu size={12} />
              <span className="mono-tabular">{runtimeLabel}</span>
            </button>
          </HelpTooltip>
        </div>
      </div>
    </header>
  );
};
