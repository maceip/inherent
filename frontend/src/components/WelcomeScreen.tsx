import React, { useLayoutEffect, useRef, useState } from 'react';
import { Bug, FlaskConical, Play } from 'lucide-react';
import type { ConformerInspectorController } from '../hooks/useConformerInspector';
import { runReverseGenieRestore } from '../utils/genieRestore';

type ModeKey = 'demo' | 'debug' | 'lab';

interface BulletItem {
  lead: string;
  body: string;
}

interface ModeItem {
  id: ModeKey;
  label: string;
  summary: string;
  whenToUse: BulletItem[];
  whatYouSee: BulletItem[];
  cta: string;
}

const ABOUT_INHERENT =
  'Inherent is a local speech intent router powered by a SmallConformer neural network. It runs entirely in your browser via ONNX, scoring 13 assistant intents (like Calendar Event or Start Timer) with zero cloud uploads.';

const MODES: ModeItem[] = [
  {
    id: 'demo',
    label: 'Interactive Demo',
    summary: 'Walk through 4 pre-recorded speech tests without using your microphone.',
    whenToUse: [
      {
        lead: 'First-time walkthrough',
        body: 'See how Inherent separates real commands from noise before recording your own voice.',
      },
      {
        lead: 'Single-pass playback',
        body: 'Press the spotlighted Play button to watch one muted pass across the current view.',
      },
    ],
    whatYouSee: [
      {
        lead: '4 real speech tests',
        body: 'Calendar hit, Gibberish reject, Muffled failure, and Start Timer clips.',
      },
      {
        lead: 'Live branch lattice',
        body: 'Top intent and competing runner-up tracked over time as audio plays.',
      },
      {
        lead: '13-head routing grid',
        body: 'Active heads ranked first against each head’s activation threshold.',
      },
    ],
    cta: 'Open Demo Walkthrough',
  },
  {
    id: 'debug',
    label: 'Debug Live Mic & Audio',
    summary: 'Test live voice or WAV files to see why an intent triggered or missed.',
    whenToUse: [
      {
        lead: 'Test real-world audio',
        body: 'Check how background noise or low volume affects detection.',
      },
      {
        lead: 'Inspect edge cases',
        body: 'See why a specific phrase crossed or fell below a trigger threshold.',
      },
    ],
    whatYouSee: [
      {
        lead: 'Audio signals',
        body: '16kHz raw waveform and 80-bin frequency spectrogram.',
      },
      {
        lead: 'Transcription',
        body: 'Spoken words detected via Web Speech or Whisper.',
      },
      {
        lead: 'Model outputs',
        body: 'Exact 0.00–1.00 confidence scores across all 13 intent heads.',
      },
    ],
    cta: 'Open Debugger',
  },
  {
    id: 'lab',
    label: 'Model Lab',
    summary: 'Inspect the 6 internal neural network layers to see how the model reached its answer.',
    whenToUse: [
      {
        lead: 'Audit encoder layers',
        body: 'Check whether self-attention locks onto key spoken frames across Blocks 01–06.',
      },
      {
        lead: 'Diagnose layer behavior',
        body: 'Compare per-frame Depthwise Conv1D activations and Macaron residual L2 norms.',
      },
    ],
    whatYouSee: [
      {
        lead: 'Multi-Head Self-Attention',
        body: 'Per-head (H1–H4) attention arcs radiating from the active playhead frame.',
      },
      {
        lead: 'Depthwise Conv1D (K=31)',
        body: 'Local temporal convolution activation magnitudes across encoder frames.',
      },
      {
        lead: 'Macaron Residual Flow',
        body: 'Measured L2 norm share for FFN, MHSA, Conv1D + GLU, and LayerNorm.',
      },
    ],
    cta: 'Open Model Lab',
  },
];

function ModeIcon({ id }: { id: ModeKey }) {
  if (id === 'demo') return <Play size={15} strokeWidth={1.9} />;
  if (id === 'debug') return <Bug size={15} strokeWidth={1.9} />;
  return <FlaskConical size={15} strokeWidth={1.9} />;
}

/** Crisp hairline diagram illustrating what the user does on each workspace mode */
function ModeHairlineDiagram({ id }: { id: ModeKey }) {
  if (id === 'demo') {
    return (
      <svg
        className="macos-hairline-svg"
        viewBox="0 0 480 74"
        fill="none"
        aria-hidden="true"
      >
        {/* Play trigger circle */}
        <circle cx="34" cy="37" r="16" stroke="#007AFF" strokeWidth="1.25" className="hl-pulse-ring" />
        <path d="M30 30L41 37L30 44V30Z" stroke="#007AFF" strokeWidth="1.25" strokeLinejoin="round" />
        {/* Hairline connector */}
        <line x1="56" y1="37" x2="88" y2="37" stroke="#CBD5E1" strokeWidth="1.25" strokeDasharray="3 3" />
        {/* Single-pass lattice nodes */}
        <rect x="94" y="22" width="76" height="30" rx="6" stroke="#94A3B8" strokeWidth="1.25" />
        <line x1="108" y1="37" x2="156" y2="37" stroke="#CBD5E1" strokeWidth="1.25" />
        <line x1="170" y1="37" x2="196" y2="37" stroke="#007AFF" strokeWidth="1.25" />
        <rect x="200" y="22" width="84" height="30" rx="6" stroke="#059669" strokeWidth="1.25" />
        <line x1="214" y1="37" x2="270" y2="37" stroke="#059669" strokeWidth="1.25" />
        <path d="M242 52 Q250 64 264 66" stroke="#94A3B8" strokeWidth="1.1" strokeDasharray="2 2" />
        {/* Sweeping playhead */}
        <line x1="120" y1="12" x2="120" y2="62" stroke="#EF4444" strokeWidth="1.25" className="hl-sweep-playhead" />
        {/* 13-head bars */}
        <line x1="308" y1="24" x2="452" y2="24" stroke="#E2E8F0" strokeWidth="1.25" />
        <line x1="308" y1="24" x2="432" y2="24" stroke="#059669" strokeWidth="2" />
        <line x1="308" y1="37" x2="452" y2="37" stroke="#E2E8F0" strokeWidth="1.25" />
        <line x1="308" y1="37" x2="392" y2="37" stroke="#007AFF" strokeWidth="2" />
        <line x1="308" y1="50" x2="452" y2="50" stroke="#E2E8F0" strokeWidth="1.25" />
        <line x1="308" y1="50" x2="342" y2="50" stroke="#94A3B8" strokeWidth="2" />
        <line x1="408" y1="17" x2="408" y2="57" stroke="#EF4444" strokeWidth="1" strokeDasharray="2 2" />
      </svg>
    );
  }

  if (id === 'debug') {
    return (
      <svg
        className="macos-hairline-svg"
        viewBox="0 0 480 74"
        fill="none"
        aria-hidden="true"
      >
        {/* Mic capsule */}
        <rect x="24" y="18" width="14" height="24" rx="7" stroke="#1D1D1F" strokeWidth="1.25" />
        <path d="M18 35C18 42.2 23.8 48 31 48C38.2 48 44 42.2 44 35" stroke="#1D1D1F" strokeWidth="1.25" strokeLinecap="round" />
        <line x1="31" y1="48" x2="31" y2="57" stroke="#1D1D1F" strokeWidth="1.25" strokeLinecap="round" />
        {/* Acoustic wave lines */}
        <path d="M54 27C58 31 58 43 54 47" stroke="#007AFF" strokeWidth="1.25" strokeLinecap="round" className="hl-wave-1" />
        <path d="M62 21C68 28 68 46 62 53" stroke="#007AFF" strokeWidth="1.25" strokeLinecap="round" className="hl-wave-2" />
        {/* Hairline waveform */}
        <path
          d="M84 37 L96 37 L102 22 L110 52 L118 16 L126 58 L134 26 L142 46 L150 32 L158 42 L166 24 L174 50 L182 37 L196 37"
          stroke="#1D1D1F"
          strokeWidth="1.25"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <line x1="204" y1="37" x2="232" y2="37" stroke="#CBD5E1" strokeWidth="1.25" strokeDasharray="3 3" />
        {/* Spectrogram grid */}
        <rect x="238" y="18" width="72" height="38" rx="5" stroke="#94A3B8" strokeWidth="1.25" />
        <line x1="238" y1="30" x2="310" y2="30" stroke="#E2E8F0" strokeWidth="1" />
        <line x1="238" y1="43" x2="310" y2="43" stroke="#E2E8F0" strokeWidth="1" />
        <line x1="262" y1="18" x2="262" y2="56" stroke="#E2E8F0" strokeWidth="1" />
        <line x1="286" y1="18" x2="286" y2="56" stroke="#E2E8F0" strokeWidth="1" />
        <line x1="274" y1="14" x2="274" y2="60" stroke="#EF4444" strokeWidth="1.25" />
        <line x1="316" y1="37" x2="340" y2="37" stroke="#CBD5E1" strokeWidth="1.25" strokeDasharray="3 3" />
        {/* Threshold check bars */}
        <line x1="346" y1="24" x2="456" y2="24" stroke="#E2E8F0" strokeWidth="1.25" />
        <line x1="346" y1="24" x2="440" y2="24" stroke="#059669" strokeWidth="2" />
        <line x1="346" y1="37" x2="456" y2="37" stroke="#E2E8F0" strokeWidth="1.25" />
        <line x1="346" y1="37" x2="412" y2="37" stroke="#007AFF" strokeWidth="2" />
        <line x1="346" y1="50" x2="456" y2="50" stroke="#E2E8F0" strokeWidth="1.25" />
        <line x1="346" y1="50" x2="372" y2="50" stroke="#94A3B8" strokeWidth="2" />
        <line x1="418" y1="17" x2="418" y2="57" stroke="#EF4444" strokeWidth="1.1" />
      </svg>
    );
  }

  return (
    <svg
      className="macos-hairline-svg"
      viewBox="0 0 480 74"
      fill="none"
      aria-hidden="true"
    >
      {/* Encoder baseline */}
      <line x1="24" y1="56" x2="310" y2="56" stroke="#CBD5E1" strokeWidth="1.25" />
      {/* Active frame marker */}
      <line x1="168" y1="12" x2="168" y2="62" stroke="#EF4444" strokeWidth="1.25" />
      {/* MHSA attention arcs */}
      <path d="M168 56 Q106 10 44 56" stroke="#007AFF" strokeWidth="1.25" className="hl-arc-1" />
      <path d="M168 56 Q132 22 96 56" stroke="#6366F1" strokeWidth="1.25" className="hl-arc-2" />
      <path d="M168 56 Q204 20 240 56" stroke="#007AFF" strokeWidth="1.25" className="hl-arc-1" />
      <path d="M168 56 Q230 12 292 56" stroke="#059669" strokeWidth="1.25" className="hl-arc-2" />
      {/* Macaron 4-layer stack */}
      <rect x="336" y="12" width="120" height="10" rx="3" stroke="#94A3B8" strokeWidth="1.1" />
      <rect x="336" y="26" width="120" height="10" rx="3" stroke="#007AFF" strokeWidth="1.25" />
      <rect x="336" y="40" width="120" height="10" rx="3" stroke="#94A3B8" strokeWidth="1.1" />
      <rect x="336" y="54" width="120" height="10" rx="3" stroke="#059669" strokeWidth="1.1" />
    </svg>
  );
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

        {/* Hairline diagram showing how this workspace operates */}
        <div className="macos-inset-group macos-diagram-card">
          <ModeHairlineDiagram id={selected.id} />
        </div>

        {/* Grouped inset preference card: About Inherent */}
        <div className="macos-inset-group">
          <div className="macos-inset-row">
            <span className="macos-row-key">About Inherent</span>
            <p className="macos-row-val">{ABOUT_INHERENT}</p>
          </div>
        </div>

        {/* Grouped inset preference card: Structured bullets */}
        <div className="macos-inset-group">
          <div className="macos-inset-row">
            <span className="macos-row-key">When to use it</span>
            <ul className="macos-bullet-list">
              {selected.whenToUse.map((item) => (
                <li key={item.lead}>
                  <strong>{item.lead}:</strong> {item.body}
                </li>
              ))}
            </ul>
          </div>
          <div className="macos-inset-row">
            <span className="macos-row-key">What you’ll see</span>
            <ul className="macos-bullet-list">
              {selected.whatYouSee.map((item) => (
                <li key={item.lead}>
                  <strong>{item.lead}:</strong> {item.body}
                </li>
              ))}
            </ul>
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
        <p>{currentMode.summary}</p>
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
