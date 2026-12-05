import React, { useState } from 'react';
import { Bug, FlaskConical, Play } from 'lucide-react';
import type { ConformerInspectorController } from '../hooks/useConformerInspector';

type ModeKey = 'demo' | 'debug' | 'lab';

interface ModeItem {
  id: ModeKey;
  label: string;
  tagline: string;
  description: string;
  highlights: string[];
  cta: string;
  iconColor: 'orange' | 'red' | 'indigo';
}

const MODES: ModeItem[] = [
  {
    id: 'demo',
    label: 'Interactive Demo',
    tagline: 'Single-pass muted walkthrough',
    description:
      'Loads a real speech sample with a quick Play spotlight — press Play to run one live ONNX pass on your current view, muted by default with no looping.',
    highlights: [
      'Highlights Play first and explains what will happen before running',
      'Runs one clean pass through your active view and stops automatically',
      'Switch between 4 real speech clips (Calendar, Gibberish, Muffled, Timer)',
    ],
    cta: 'Open Demo Walkthrough →',
    iconColor: 'orange',
  },
  {
    id: 'debug',
    label: 'Debug Live Mic & Audio',
    tagline: 'Record or upload WAV to triage',
    description:
      'Record your own voice or upload any WAV file, press Play, and trace raw 16kHz PCM waveform, 80-bin Log-Mel spectrogram, and live 13-head intent routing scores.',
    highlights: [
      'Live microphone capture with Web Speech API word lattice',
      'On-demand in-browser Whisper Tiny ONNX word transcription',
      'Click or scrub the red playhead to inspect any millisecond',
    ],
    cta: 'Open Debugger →',
    iconColor: 'red',
  },
  {
    id: 'lab',
    label: 'Model Lab',
    tagline: 'Inspect Conformer encoder layers',
    description:
      'Inspect internal SmallConformer layers across Blocks 01–06: Multi-Head Self-Attention routing arcs, K=31 Depthwise Conv1D activations, and Macaron residual L2 norms.',
    highlights: [
      'Real intermediate tensors exported from EC2 production best.pt',
      'Filter individual attention heads (H1–H4) per Conformer block',
      'Export frame-level telemetry and 13-head probabilities as JSON',
    ],
    cta: 'Open Model Lab →',
    iconColor: 'indigo',
  },
];

function ModeIcon({ id }: { id: ModeKey }) {
  if (id === 'demo') return <Play size={16} fill="currentColor" />;
  if (id === 'debug') return <Bug size={16} />;
  return <FlaskConical size={16} />;
}

interface ModePickerWindowProps {
  inspector: ConformerInspectorController;
  variant: 'landing' | 'popover';
  onSelectDone?: () => void;
}

export const ModePickerWindow: React.FC<ModePickerWindowProps> = ({
  inspector,
  variant,
  onSelectDone,
}) => {
  const { appMode, startAutomatedDemo, enterDebugMode, enterLabMode, onnxStatus } = inspector;
  const initialFocus: ModeKey =
    appMode === 'debug' || appMode === 'lab' || appMode === 'demo' ? appMode : 'demo';
  const [selectedId, setSelectedId] = useState<ModeKey>(initialFocus);

  const selected = MODES.find((m) => m.id === selectedId) ?? MODES[0];

  const launchMode = (id: ModeKey) => {
    setSelectedId(id);
    if (id === 'demo') void startAutomatedDemo();
    else if (id === 'debug') void enterDebugMode();
    else void enterLabMode();
    onSelectDone?.();
  };

  return (
    <div
      className={`mode-window-card is-${variant}`}
      role="region"
      aria-label="Inherent Workspace Modes"
    >
      <div className="mode-window-chrome">
        <span className="mode-window-title">
          Inherent — On-Device SmallConformer Audio Intent Router
        </span>
        <span className="mode-window-meta mono-tabular">{onnxStatus.provider.toUpperCase()}</span>
      </div>

      <div className="mode-window-split">
        {/* Left Sidebar Column: 3 Mode Buttons (no hover highlight, stable fixed dimensions) */}
        <nav className="mode-sidebar-col" aria-label="Mode List">
          {MODES.map((m) => {
            const isSelected = m.id === selected.id;
            const isActiveMode = appMode === m.id;
            return (
              <button
                key={m.id}
                id={variant === 'landing' ? `mode-card-${m.id}` : `popover-mode-${m.id}`}
                type="button"
                className={`mode-list-btn ${isSelected ? 'is-focused' : ''} ${isActiveMode ? 'is-current' : ''}`}
                onClick={() => {
                  if (variant === 'landing' && selectedId !== m.id) {
                    setSelectedId(m.id);
                  } else {
                    launchMode(m.id);
                  }
                }}
              >
                <span className={`mode-icon-badge ${m.iconColor}`}>
                  <ModeIcon id={m.id} />
                </span>
                <span className="mode-list-text">
                  <strong>{m.label}</strong>
                  <span>{m.tagline}</span>
                </span>
              </button>
            );
          })}
        </nav>

        {/* Right Detail Column: Description + Direct Click to Launch */}
        <div className="mode-detail-col">
          <div className="mode-detail-head">
            <span className={`mode-icon-badge lg ${selected.iconColor}`}>
              <ModeIcon id={selected.id} />
            </span>
            <div>
              <h3>{selected.label}</h3>
              <span className="mode-detail-sub">{selected.tagline}</span>
            </div>
          </div>

          <p className="mode-detail-desc">{selected.description}</p>

          <ul className="mode-detail-list">
            {selected.highlights.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>

          <button
            type="button"
            className={`mode-launch-btn ${selected.iconColor}`}
            onClick={() => launchMode(selected.id)}
          >
            {selected.cta}
          </button>
        </div>
      </div>
    </div>
  );
};

interface ModeSidebarPanelProps {
  inspector: ConformerInspectorController;
  onSelectDone?: () => void;
}

/** Real macOS-style docked left sidebar that smoothly pushes the workspace over */
export const ModeSidebarPanel: React.FC<ModeSidebarPanelProps> = ({ inspector, onSelectDone }) => {
  const { appMode, startAutomatedDemo, enterDebugMode, enterLabMode } = inspector;

  const launchMode = (id: ModeKey) => {
    if (id === 'demo') void startAutomatedDemo();
    else if (id === 'debug') void enterDebugMode();
    else void enterLabMode();
    onSelectDone?.();
  };

  const currentMode = MODES.find((m) => m.id === appMode) ?? MODES[0];

  return (
    <div className="docked-sidebar-content">
      <div className="docked-sidebar-head">Workspaces</div>
      <nav className="docked-sidebar-nav" aria-label="Workspace Mode Switcher">
        {MODES.map((m) => {
          const isCurrent = appMode === m.id;
          return (
            <button
              key={m.id}
              id={`sidebar-mode-${m.id}`}
              type="button"
              className={`docked-mode-btn ${isCurrent ? 'is-current' : ''}`}
              onClick={() => launchMode(m.id)}
            >
              <span className={`mode-icon-badge ${m.iconColor}`}>
                <ModeIcon id={m.id} />
              </span>
              <span className="mode-list-text">
                <strong>{m.label}</strong>
                <span>{m.tagline}</span>
              </span>
            </button>
          );
        })}
      </nav>
      <div className="docked-sidebar-desc">
        <p>{currentMode.description}</p>
      </div>
    </div>
  );
};

interface WelcomeScreenProps {
  inspector: ConformerInspectorController;
}

export const WelcomeScreen: React.FC<WelcomeScreenProps> = ({ inspector }) => (
  <section className="welcome-stage" aria-label="Inherent Launch Window">
    <ModePickerWindow inspector={inspector} variant="landing" />
  </section>
);
