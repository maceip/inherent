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
    label: 'Automated Demo',
    tagline: 'Muted 4-sample walkthrough',
    description:
      'Steps automatically through 4 real speech captures (Calendar Hit, Gibberish Reject, Muffled Fail, and Start Timer) muted by default so you can watch live 13-head ONNX intent branching.',
    highlights: [
      'Muted by default so noisy failure clips never blast speakers',
      'Streams real prefix ONNX inference into the Intent Branch Lattice',
      'Click any sample pill at any time to pause and inspect',
    ],
    cta: 'Start Muted Demo →',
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
  const [hoveredId, setHoveredId] = useState<ModeKey>(initialFocus);

  const selected = MODES.find((m) => m.id === hoveredId) ?? MODES[0];

  const launchMode = (id: ModeKey) => {
    if (id === 'demo') void startAutomatedDemo();
    else if (id === 'debug') void enterDebugMode();
    else void enterLabMode();
    onSelectDone?.();
  };

  return (
    <div
      className={`mode-window-card is-${variant}`}
      role="dialog"
      aria-label="Inherent Workspace Modes"
    >
      <div className="mode-window-chrome">
        <div className="window-traffic-dots" aria-hidden="true">
          <span className="dot red" />
          <span className="dot amber" />
          <span className="dot green" />
        </div>
        <span className="mode-window-title">
          Inherent — On-Device SmallConformer Audio Intent Router
        </span>
        <span className="mode-window-meta mono-tabular">{onnxStatus.provider.toUpperCase()}</span>
      </div>

      <div className="mode-window-split">
        {/* Left Sidebar Column: 3 Mode Buttons */}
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
                onMouseEnter={() => setHoveredId(m.id)}
                onFocus={() => setHoveredId(m.id)}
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

interface WelcomeScreenProps {
  inspector: ConformerInspectorController;
}

export const WelcomeScreen: React.FC<WelcomeScreenProps> = ({ inspector }) => (
  <section className="welcome-stage" aria-label="Inherent Launch Window">
    <ModePickerWindow inspector={inspector} variant="landing" />
  </section>
);
