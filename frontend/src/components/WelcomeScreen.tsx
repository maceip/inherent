import React, { useLayoutEffect, useRef, useState } from 'react';
import { Bug, FlaskConical, Play } from 'lucide-react';
import type { ConformerInspectorController } from '../hooks/useConformerInspector';
import { runReverseGenieRestore } from '../utils/genieRestore';

type ModeKey = 'demo' | 'debug' | 'lab';

interface ModeItem {
  id: ModeKey;
  label: string;
  summary: string;
  whatItDoes: string;
  whenToUse: string;
  whatYouSee: string;
  cta: string;
}

const MODES: ModeItem[] = [
  {
    id: 'debug',
    label: 'Debug Live Mic & Audio',
    summary: 'Record your voice or upload a WAV file to see why an intent triggered or missed.',
    whatItDoes:
      'Captures audio from your microphone (or decodes a WAV file you upload) and runs the real on-device ONNX model locally in your browser. Nothing is sent to a server.',
    whenToUse:
      'Use this when you want to test real speech, check if background noise or low volume breaks detection, or verify why a phrase crossed or fell below a trigger threshold.',
    whatYouSee:
      'The 16kHz raw sound wave, the 80-bin frequency spectrogram, the spoken words heard (Web Speech / Whisper), and exact 0.00–1.00 confidence bars for all 13 intent heads.',
    cta: 'Open Debugger',
  },
  {
    id: 'lab',
    label: 'Model Lab',
    summary: 'Inspect the 6 internal neural network layers to see how the model reached its answer.',
    whatItDoes:
      'Opens the live internal activations of the 6-layer SmallConformer encoder on a speech clip so you can inspect what the neural network is focusing on at every 40ms frame.',
    whenToUse:
      'Use this when you are tuning, auditing, or diagnosing the model architecture itself — for example, checking whether self-attention locks onto key words or whether a layer is collapsing.',
    whatYouSee:
      'Block 01–06 selector, Multi-Head Self-Attention arcs (filterable by head H1–H4), Depthwise Conv1D (K=31) local activation bars, and Macaron Residual Flow L2 norms.',
    cta: 'Open Model Lab',
  },
  {
    id: 'demo',
    label: 'Interactive Demo',
    summary: 'Walk through 4 pre-recorded speech tests without using your microphone.',
    whatItDoes:
      'Loads 4 real audio test clips (Calendar hit, Gibberish reject, Muffled failure, and Start Timer) muted by default, then highlights the Play button so you can run one clean pass.',
    whenToUse:
      'Use this for a quick first look at how Inherent separates real commands from noise without recording your own voice.',
    whatYouSee:
      'A Play spotlight walkthrough followed by one live pass of the Intent-Routing Branch Lattice and the 13-head ONNX output grid.',
    cta: 'Open Demo Walkthrough',
  },
];

function ModeIcon({ id }: { id: ModeKey }) {
  if (id === 'demo') return <Play size={15} strokeWidth={1.9} />;
  if (id === 'debug') return <Bug size={15} strokeWidth={1.9} />;
  return <FlaskConical size={15} strokeWidth={1.9} />;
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
    appMode === 'debug' || appMode === 'lab' || appMode === 'demo' ? appMode : 'debug';
  const [selectedId, setSelectedId] = useState<ModeKey>(initialFocus);
  const settingsCardRef = useRef<HTMLDivElement | null>(null);
  const hasPlayedGenieRef = useRef(false);

  // Run authentic reverse macOS Genie mesh restore ONLY on the launch overlay card
  useLayoutEffect(() => {
    if (variant !== 'landing' || hasPlayedGenieRef.current || !settingsCardRef.current) return;
    hasPlayedGenieRef.current = true;
    return runReverseGenieRestore(settingsCardRef.current, 500);
  }, [variant]);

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
      ref={settingsCardRef}
      className={`macos-settings-window is-${variant}`}
      role="region"
      aria-label="Inherent Settings and Mode Picker"
    >
      {/* Left macOS System Settings Sidebar */}
      <nav className="macos-settings-sidebar" aria-label="Workspace Modes">
        <div className="macos-sidebar-section-label">Inherent</div>
        {MODES.map((m) => {
          const isSelected = m.id === selected.id;
          return (
            <button
              key={m.id}
              id={variant === 'landing' ? `mode-card-${m.id}` : `popover-mode-${m.id}`}
              type="button"
              className={`macos-sidebar-row ${isSelected ? 'is-selected' : ''}`}
              onClick={() => setSelectedId(m.id)}
            >
              <span className="macos-sidebar-icon" aria-hidden="true">
                <ModeIcon id={m.id} />
              </span>
              <span className="macos-sidebar-label">{m.label}</span>
            </button>
          );
        })}
        <div className="macos-sidebar-footer mono-tabular">
          Runtime: {onnxStatus.provider.toUpperCase()}
        </div>
      </nav>

      {/* Right macOS System Settings Detail Pane */}
      <div className="macos-settings-detail">
        <div className="macos-detail-header">
          <h2>{selected.label}</h2>
          <p>{selected.summary}</p>
        </div>

        {/* Grouped inset preference card: About Inherent */}
        <div className="macos-inset-group">
          <div className="macos-inset-row">
            <span className="macos-row-key">About Inherent</span>
            <p className="macos-row-val">
              Inherent is an on-device speech intent router. It listens to short audio clips in your
              browser using a SmallConformer neural network and scores 13 assistant intents (like
              Calendar Event or Start Timer) locally with zero cloud upload.
            </p>
          </div>
        </div>

        {/* Grouped inset preference card: Selected mode breakdown */}
        <div className="macos-inset-group">
          <div className="macos-inset-row">
            <span className="macos-row-key">What it does</span>
            <p className="macos-row-val">{selected.whatItDoes}</p>
          </div>
          <div className="macos-inset-row">
            <span className="macos-row-key">When to use it</span>
            <p className="macos-row-val">{selected.whenToUse}</p>
          </div>
          <div className="macos-inset-row">
            <span className="macos-row-key">What you will see</span>
            <p className="macos-row-val">{selected.whatYouSee}</p>
          </div>
        </div>

        <div className="macos-detail-actions">
          <button
            type="button"
            className="macos-primary-btn"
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
              className={`macos-sidebar-row ${isCurrent ? 'is-selected' : ''}`}
              onClick={() => launchMode(m.id)}
            >
              <span className="macos-sidebar-icon" aria-hidden="true">
                <ModeIcon id={m.id} />
              </span>
              <span className="macos-sidebar-label">{m.label}</span>
            </button>
          );
        })}
      </nav>
      <div className="docked-sidebar-desc">
        <p>{currentMode.whatItDoes}</p>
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
