import React from 'react';
import { Activity, Mic, Play, Sliders } from 'lucide-react';
import type { ConformerInspectorController } from '../hooks/useConformerInspector';

interface WelcomeScreenProps {
  inspector: ConformerInspectorController;
}

export const WelcomeScreen: React.FC<WelcomeScreenProps> = ({ inspector }) => {
  const { startAutomatedDemo, enterDebugMode, enterLabMode, onnxStatus } = inspector;

  return (
    <section className="welcome-stage" aria-label="Welcome to Inherent">
      <div className="welcome-hero">
        <div className="welcome-eyebrow mono-tabular">
          <Activity size={13} />
          <span>maceip/inherent · SmallConformer ONNX ({onnxStatus.provider.toUpperCase()})</span>
        </div>
        <h2 className="welcome-title">How do you want to use Inherent?</h2>
        <p className="welcome-subtitle">
          Inherent runs a 6-block SmallConformer directly in your browser to classify live speech
          into 13 actionable intents — no server required. Pick a mode to get started:
        </p>
      </div>

      <div className="welcome-cards-grid">
        <button
          id="mode-card-demo"
          type="button"
          className="welcome-mode-card featured"
          onClick={() => void startAutomatedDemo()}
        >
          <span className="mode-card-icon orange">
            <Play size={20} fill="currentColor" />
          </span>
          <h3>Watch Automated Demo</h3>
          <p>
            Automatically steps through 4 real audio samples (Calendar Hit, Gibberish Reject,
            Muffled Fail, Start Timer) muted by default so you can watch live intent branching.
          </p>
          <span className="mode-card-cta">Start Muted Demo →</span>
        </button>

        <button
          id="mode-card-debug"
          type="button"
          className="welcome-mode-card"
          onClick={() => void enterDebugMode()}
        >
          <span className="mode-card-icon emerald">
            <Mic size={20} />
          </span>
          <h3>Debug Live Mic &amp; Audio</h3>
          <p>
            Record your own voice or upload a WAV file, hit Play, and trace waveform, Log-Mel
            spectrogram, and live 13-head intent routing scores in real time.
          </p>
          <span className="mode-card-cta">Open Debugger →</span>
        </button>

        <button
          id="mode-card-lab"
          type="button"
          className="welcome-mode-card"
          onClick={() => void enterLabMode()}
        >
          <span className="mode-card-icon indigo">
            <Sliders size={20} />
          </span>
          <h3>Inspect Encoder &amp; Layers</h3>
          <p>
            Inspect per-block Multi-Head Self-Attention weights, K=31 Depthwise Conv1D activations,
            and Macaron residual L2 norms for model evaluation and export.
          </p>
          <span className="mode-card-cta">Open Model Lab →</span>
        </button>
      </div>
    </section>
  );
};
