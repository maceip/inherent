import React, { useState } from 'react';
import {
  Diamond,
  Download,
  Grid,
  Layers,
  Menu,
  Mic,
  MicOff,
  Pause,
  Play,
  Repeat,
  Settings,
  SkipBack,
  SkipForward,
  Square,
  Trash2,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { formatTimecode } from '../dsp/conformerEngine';
import type { ConformerInspectorController } from '../hooks/useConformerInspector';
import type { PlaybackRate } from '../types/conformer';
import { HelpTooltip } from './HelpTooltip';

interface TransportHudProps {
  inspector: ConformerInspectorController;
  theme: 'light' | 'dark';
}

interface MorphSlotProps {
  visible: boolean;
  maxWidthPx: number;
  children: React.ReactNode;
}

/** Smoothly expands or collapses a contextual control slot inside the morphing dock pill */
const MorphSlot: React.FC<MorphSlotProps> = ({ visible, maxWidthPx, children }) => (
  <div
    className={`dock-morph-slot ${visible ? 'is-open' : 'is-closed'}`}
    style={{ '--slot-max-w': `${maxWidthPx}px` } as React.CSSProperties}
    aria-hidden={!visible}
  >
    <div className="dock-morph-slot-inner">{children}</div>
  </div>
);

export const TransportHud: React.FC<TransportHudProps> = ({ inspector, theme }) => {
  const {
    activeTab,
    hasAudio,
    isMicActive,
    micInputLevel,
    toggleMicrophone,
    clearAudio,
    isPlaying,
    togglePlay,
    stop,
    stepFrame,
    currentTime,
    duration,
    playbackRate,
    setPlaybackRate,
    loopEnabled,
    setLoopEnabled,
    zoomLevel,
    setZoomLevel,
    cycleZoomLevel,
    gridSnap,
    setGridSnap,
    showOverlays,
    setShowOverlays,
    exportTelemetryJson,
    activeMelFrame,
    statusMessage,
  } = inspector;

  const [dockMenuOpen, setDockMenuOpen] = useState(false);

  // Per-stage contextual visibility so the dock dynamically resizes between tabs:
  // - Flow:       Zoom, Grid, Layers, Diamond, Cogwheel (widest full-triage dock)
  // - Stage 1:    Zoom, Grid, Layers, Diamond, Cogwheel (10ms mel + 4x stride focus)
  // - Block MHSA: Grid, Layers, Cogwheel (no Zoom or 10ms Diamond -> smoothly contracts)
  // - Output:     Compact playback + Download + Menu only (cleanest compact pill!)
  const showZoom = activeTab === 'end-to-end' || activeTab === 'stage1-subsampling';
  const showGrid = activeTab !== 'output-ctc-lattice';
  const showLayers = activeTab !== 'output-ctc-lattice';
  const showDiamond = activeTab === 'end-to-end' || activeTab === 'stage1-subsampling';
  const showCog = activeTab !== 'output-ctc-lattice';
  const showAnyCanvasTools = showZoom || showGrid || showLayers || showDiamond || showCog;

  const zoomLabel = zoomLevel === 1 ? '1:1' : zoomLevel === 1.1 ? '1.1×' : '2×';

  const handleResetView = () => {
    setZoomLevel(1);
    setGridSnap(true);
    setShowOverlays(true);
  };

  return (
    <footer
      className={`morph-dock-stage ${theme === 'dark' ? 'is-dark' : 'is-light'}`}
      aria-label="Dynamic Audio Control Panel Dock"
    >
      <div className="morph-dock-pill" data-active-tab={activeTab}>
        {/* 1. Record Mic Pill */}
        <HelpTooltip
          title={isMicActive ? 'Stop Recording' : 'Record Microphone'}
          body={
            isMicActive
              ? 'Click Stop to lock your recording, then press Play (Space) to listen back.'
              : 'Record live audio from your microphone, then press Stop or Play to inspect.'
          }
          align="left"
          placement="top"
        >
          <button
            id="live-mic-btn"
            type="button"
            className={`dock-record-btn ${isMicActive ? 'recording' : ''}`}
            onClick={() => void toggleMicrophone()}
          >
            {isMicActive ? <MicOff size={14} /> : <Mic size={14} />}
            <span>{isMicActive ? 'Stop' : 'Mic'}</span>
            {isMicActive && (
              <span className="mic-level-meter" aria-hidden="true">
                <i style={{ width: `${Math.round(micInputLevel * 100)}%` }} />
              </span>
            )}
          </button>
        </HelpTooltip>

        {/* 2. Core Playback Inner Capsule */}
        <div className="dock-sub-capsule" role="group" aria-label="Playback controls">
          <HelpTooltip
            title="Step Back"
            body="Step back 40ms (1 stride frame). Hold Shift for 10ms."
            align="center"
            placement="top"
          >
            <button
              id="transport-step-back"
              type="button"
              className="transport-btn"
              disabled={!hasAudio}
              onClick={(e) => stepFrame(-1, e.shiftKey ? '10ms' : '40ms')}
              aria-label="Step backward one frame"
            >
              <SkipBack size={13} fill="currentColor" />
            </button>
          </HelpTooltip>

          <HelpTooltip
            title={isPlaying ? 'Pause' : 'Play'}
            body="Play or pause audio (Spacebar)."
            align="center"
            placement="top"
          >
            <button
              id="transport-play-pause"
              type="button"
              className={`transport-play-btn ${isPlaying ? 'playing' : ''}`}
              disabled={!hasAudio && !isMicActive}
              onClick={() => void togglePlay()}
              aria-label={isPlaying ? 'Pause' : 'Play'}
            >
              {isPlaying ? (
                <Pause size={14} fill="currentColor" strokeWidth={2.2} />
              ) : (
                <Play size={14} fill="currentColor" strokeWidth={2} style={{ marginLeft: 1.5 }} />
              )}
            </button>
          </HelpTooltip>

          <HelpTooltip
            title="Stop & Rewind"
            body="Stop playback and reset playhead to 00:00.00."
            align="center"
            placement="top"
          >
            <button
              id="transport-stop"
              type="button"
              className="transport-btn"
              disabled={!hasAudio}
              onClick={stop}
              aria-label="Stop"
            >
              <Square size={10} fill="currentColor" />
            </button>
          </HelpTooltip>

          <HelpTooltip
            title="Step Forward"
            body="Step forward 40ms (1 stride frame). Hold Shift for 10ms."
            align="center"
            placement="top"
          >
            <button
              id="transport-step-forward"
              type="button"
              className="transport-btn"
              disabled={!hasAudio}
              onClick={(e) => stepFrame(1, e.shiftKey ? '10ms' : '40ms')}
              aria-label="Step forward one frame"
            >
              <SkipForward size={13} fill="currentColor" />
            </button>
          </HelpTooltip>

          <HelpTooltip
            title="Loop Playback"
            body="Repeat continuously from the start."
            align="center"
            placement="top"
          >
            <button
              type="button"
              className={`transport-btn ${loopEnabled ? 'active' : ''}`}
              onClick={() => setLoopEnabled((v) => !v)}
              aria-label="Toggle loop"
            >
              <Repeat size={13} />
            </button>
          </HelpTooltip>

          <HelpTooltip
            title="Playback Speed"
            body="Adjust playback speed (0.5x, 1x, 2x)."
            align="center"
            placement="top"
          >
            <div className="speed-select-wrap">
              <select
                id="transport-speed-select"
                className="speed-select"
                value={playbackRate}
                onChange={(e) => setPlaybackRate(Number(e.target.value) as PlaybackRate)}
                aria-label="Playback speed"
              >
                <option value={0.5}>0.5x</option>
                <option value={1}>1x</option>
                <option value={2}>2x</option>
              </select>
            </div>
          </HelpTooltip>

          <HelpTooltip
            title="Timecode"
            body={`Active Mel Frame #${activeMelFrame} (10ms hop).`}
            align="center"
            placement="top"
          >
            <output id="transport-timecode" className="transport-timecode" aria-live="off">
              {formatTimecode(currentTime)}
              <span className="timecode-duration"> / {formatTimecode(duration)}</span>
            </output>
          </HelpTooltip>
        </div>

        {/* 3. Dynamically Resizing Stage-Contextual Tools Capsule */}
        <MorphSlot visible={showAnyCanvasTools} maxWidthPx={360}>
          <div className="dock-sub-capsule dock-tools-capsule" role="toolbar" aria-label="Stage view controls">
            {/* Magnifying Glass Zoom Out / 1:1 / Zoom In (Flow & Stage 1) */}
            <MorphSlot visible={showZoom} maxWidthPx={120}>
              <div className="dock-inline-group">
                <HelpTooltip title="Zoom Out" body="Decrease horizontal timeline magnification." align="center" placement="top">
                  <button
                    id="dock-zoom-out"
                    type="button"
                    className="dock-tool-btn"
                    onClick={() => setZoomLevel(zoomLevel === 2 ? 1.1 : 1)}
                    aria-label="Zoom out"
                  >
                    <ZoomOut size={14} />
                  </button>
                </HelpTooltip>

                <HelpTooltip title="Zoom Ratio (1:1)" body="Cycle 1:1, 1.1x, and 2x timeline magnification." align="center" placement="top">
                  <button
                    id="dock-zoom-ratio"
                    type="button"
                    className={`dock-ratio-pill ${zoomLevel !== 1 ? 'active' : ''}`}
                    onClick={cycleZoomLevel}
                    aria-label="Cycle zoom ratio"
                  >
                    {zoomLabel}
                  </button>
                </HelpTooltip>

                <HelpTooltip title="Zoom In" body="Magnify waveform and spectrogram horizontally." align="center" placement="top">
                  <button
                    id="dock-zoom-in"
                    type="button"
                    className="dock-tool-btn"
                    onClick={() => setZoomLevel(zoomLevel === 1 ? 1.1 : 2)}
                    aria-label="Zoom in"
                  >
                    <ZoomIn size={14} />
                  </button>
                </HelpTooltip>

                <span className="dock-sep" aria-hidden="true" />
              </div>
            </MorphSlot>

            {/* Grid Snap (Flow, Stage 1, Block MHSA) */}
            <MorphSlot visible={showGrid} maxWidthPx={36}>
              <HelpTooltip
                title="40ms Grid Snap"
                body={gridSnap ? 'Grid snap ON (40ms stride frames).' : 'Grid snap OFF (free scrub).'}
                align="center"
                placement="top"
              >
                <button
                  id="grid-snap-btn"
                  type="button"
                  className={`dock-tool-btn ${gridSnap ? 'active' : ''}`}
                  onClick={() => setGridSnap((v) => !v)}
                  aria-pressed={gridSnap}
                  aria-label="Toggle grid snap"
                >
                  <Grid size={14} />
                </button>
              </HelpTooltip>
            </MorphSlot>

            {/* Layers Side-Card Toggle (Flow, Stage 1, Block MHSA) */}
            <MorphSlot visible={showLayers} maxWidthPx={36}>
              <HelpTooltip
                title="Toggle Side Inspector Card"
                body={showOverlays ? 'Hide floating telemetry card.' : 'Show floating telemetry card.'}
                align="center"
                placement="top"
              >
                <button
                  id="layer-overlay-btn"
                  type="button"
                  className={`dock-tool-btn ${showOverlays ? 'active' : ''}`}
                  onClick={() => setShowOverlays((v) => !v)}
                  aria-pressed={showOverlays}
                  aria-label="Toggle layer overlays"
                >
                  <Layers size={14} />
                </button>
              </HelpTooltip>
            </MorphSlot>

            {/* Diamond +10ms Fine Mel Step (Flow & Stage 1) */}
            <MorphSlot visible={showDiamond} maxWidthPx={36}>
              <HelpTooltip
                title="Fine Step (+10ms Mel)"
                body="Advance playhead by exactly 10ms (one Log-Mel frame)."
                align="center"
                placement="top"
              >
                <button
                  id="dock-fine-step"
                  type="button"
                  className="dock-tool-btn"
                  disabled={!hasAudio}
                  onClick={() => stepFrame(1, '10ms')}
                  aria-label="Fine step 10ms"
                >
                  <Diamond size={13} />
                </button>
              </HelpTooltip>
            </MorphSlot>

            {/* Cogwheel Reset View (Flow, Stage 1, Block MHSA) */}
            <MorphSlot visible={showCog} maxWidthPx={36}>
              <HelpTooltip
                title="Reset Layout & View"
                body="Reset zoom to 1:1, re-enable 40ms grid snap, and show the side inspector card."
                align="center"
                placement="top"
              >
                <button
                  id="dock-reset-view"
                  type="button"
                  className="dock-tool-btn"
                  onClick={handleResetView}
                  aria-label="Reset view settings"
                >
                  <Settings size={14} />
                </button>
              </HelpTooltip>
            </MorphSlot>
          </div>
        </MorphSlot>

        {/* 4. Right Utilities: Download JSON + Hamburger Menu */}
        <div className="dock-end-group">
          <HelpTooltip
            title="Download Telemetry JSON"
            body="Export active frame RMS dB, audio metadata, and live 13-head ONNX scores as JSON."
            align="right"
            placement="top"
          >
            <button
              id="export-tensors-btn"
              type="button"
              className="dock-tool-btn"
              disabled={!hasAudio}
              onClick={exportTelemetryJson}
              aria-label="Export telemetry JSON"
            >
              <Download size={14} />
            </button>
          </HelpTooltip>

          <div className="dock-menu-wrap">
            <HelpTooltip
              title="Dock Menu"
              body="Open quick actions: clear audio buffer, reset view, or inspect current status."
              align="right"
              placement="top"
            >
              <button
                id="dock-hamburger-btn"
                type="button"
                className={`dock-tool-btn ${dockMenuOpen ? 'active' : ''}`}
                onClick={() => setDockMenuOpen((v) => !v)}
                aria-expanded={dockMenuOpen}
                aria-label="Open dock menu"
              >
                <Menu size={14} />
              </button>
            </HelpTooltip>

            {dockMenuOpen && (
              <div className="dock-up-popover" role="dialog" aria-label="Control Dock Menu">
                <div className="dock-up-head">
                  <strong>Control Dock</strong>
                  <span className="mono-tabular">{activeTab}</span>
                </div>
                {statusMessage && <p className="dock-up-status">{statusMessage}</p>}
                <button
                  type="button"
                  className="view-toggle-row"
                  onClick={() => {
                    handleResetView();
                    setDockMenuOpen(false);
                  }}
                >
                  <span className="view-toggle-left">
                    <Settings size={13} />
                    <span>Reset View Layout</span>
                  </span>
                </button>
                <button
                  id="clear-audio-btn"
                  type="button"
                  className="view-toggle-row"
                  disabled={!hasAudio}
                  onClick={() => {
                    clearAudio();
                    setDockMenuOpen(false);
                  }}
                >
                  <span className="view-toggle-left">
                    <Trash2 size={13} />
                    <span>Clear Audio Buffer</span>
                  </span>
                </button>
              </div>
            )}
          </div>
        </div>
      </div>
    </footer>
  );
};
