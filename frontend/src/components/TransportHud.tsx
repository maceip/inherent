import React from 'react';
import {
  Diamond,
  Download,
  Grid,
  Layers,
  Pause,
  Play,
  Repeat,
  RotateCcw,
  SkipBack,
  SkipForward,
  Square,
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
  compactTimecode?: boolean;
}

export const TransportHud: React.FC<TransportHudProps> = ({
  inspector,
  theme,
  compactTimecode = false,
}) => {
  const {
    hasAudio,
    isMicActive,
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
    gridSnap,
    setGridSnap,
    showOverlays,
    setShowOverlays,
    exportTelemetryJson,
    activeMelFrame,
    statusMessage,
  } = inspector;

  return (
    <section
      className={`transport-hud-bar ${theme === 'dark' ? 'is-dark' : 'is-light'}`}
      aria-label="Audio Transport and Telemetry Toolbar"
    >
      {/* Floating Dark Charcoal Pill Transport Controller (#1F242D) */}
      <div className="transport-pill" role="group" aria-label="Playback controls">
        <HelpTooltip
          title="Step Back"
          body="Move the playhead back 40ms (1 stride frame). Hold Shift while clicking to step 10ms (1 mel frame)."
          align="left"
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
          title={isPlaying ? 'Pause Playback' : 'Play Audio'}
          body={
            hasAudio || isMicActive
              ? 'Play or pause your recorded/uploaded audio (Spacebar). If Mic is recording, clicking Play stops recording and plays it back.'
              : 'Record with Mic or upload a WAV file first, then press Play to listen.'
          }
          align="left"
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
          body="Stop playback and reset the playhead back to 00:00.00."
          align="left"
        >
          <button
            id="transport-stop"
            type="button"
            className="transport-btn"
            disabled={!hasAudio}
            onClick={stop}
            aria-label="Stop"
          >
            <Square size={11} fill="currentColor" />
          </button>
        </HelpTooltip>

        <HelpTooltip
          title="Step Forward"
          body="Move the playhead forward 40ms (1 stride frame). Hold Shift while clicking to step 10ms (1 mel frame)."
          align="left"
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

        <span className="transport-divider" aria-hidden="true" />

        <HelpTooltip
          title="Loop Playback"
          body="When enabled, audio playback repeats continuously from the start when it reaches the end."
          align="center"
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
          body="Slow down to 0.5x to inspect fast speech transitions, or speed up to 2x."
          align="center"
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

        <span className="transport-divider" aria-hidden="true" />

        <HelpTooltip
          title="Playhead Timecode"
          body={`Current position / total clip duration. Active Mel Frame #${activeMelFrame} (10ms hop).`}
          align="center"
        >
          <output id="transport-timecode" className="transport-timecode" aria-live="off">
            {formatTimecode(currentTime)}
            {!compactTimecode && (
              <span className="timecode-duration"> / {formatTimecode(duration)}</span>
            )}
          </output>
        </HelpTooltip>
      </div>

      {statusMessage && (
        <span className="transport-status-pill" role="status">
          {statusMessage}
        </span>
      )}

      {/* Right-Side Studio Toolbar Icons */}
      <div className="hud-right-tools" role="toolbar" aria-label="Canvas display controls">
        <HelpTooltip title="Zoom Out" body="Decrease horizontal timeline magnification." align="right">
          <button
            type="button"
            className="hud-tool-btn"
            onClick={() => setZoomLevel(zoomLevel === 2 ? 1.1 : 1)}
            aria-label="Zoom out"
          >
            <ZoomOut size={14} />
          </button>
        </HelpTooltip>

        <HelpTooltip title="Zoom In" body="Magnify the waveform and Log-Mel spectrogram horizontally." align="right">
          <button
            type="button"
            className="hud-tool-btn"
            onClick={() => setZoomLevel(zoomLevel === 1 ? 1.1 : 2)}
            aria-label="Zoom in"
          >
            <ZoomIn size={14} />
          </button>
        </HelpTooltip>

        <button
          id="zoom-1-1-btn"
          type="button"
          className={`hud-zoom-pill ${zoomLevel === 1.1 ? 'active' : ''}`}
          onClick={() => setZoomLevel(zoomLevel === 1.1 ? 1 : 1.1)}
          title="1.1x zoom"
        >
          1.1x
        </button>

        <button
          id="zoom-2x-btn"
          type="button"
          className={`hud-zoom-pill ${zoomLevel === 2 ? 'active' : ''}`}
          onClick={() => setZoomLevel(zoomLevel === 2 ? 1 : 2)}
          title="2x zoom"
        >
          2x
        </button>

        <span className="hud-tool-sep" aria-hidden="true" />

        <HelpTooltip
          title="40ms Grid Snap"
          body="Snap scrubbing to 40ms Conformer encoder stride boundaries (4x 10ms mel frames). Turn off for continuous free scrubbing."
          align="right"
        >
          <button
            id="grid-snap-btn"
            type="button"
            className={`hud-tool-btn ${gridSnap ? 'active' : ''}`}
            onClick={() => setGridSnap((v) => !v)}
            aria-pressed={gridSnap}
            aria-label="Toggle grid snap"
          >
            <Grid size={14} />
          </button>
        </HelpTooltip>

        <HelpTooltip
          title="Toggle Side Telemetry Card"
          body="Show or hide the right-hand real-time ONNX / spectrum inspector card to give the spectrogram full width."
          align="right"
        >
          <button
            id="layer-overlay-btn"
            type="button"
            className={`hud-tool-btn ${showOverlays ? 'active' : ''}`}
            onClick={() => setShowOverlays((v) => !v)}
            aria-pressed={showOverlays}
            aria-label="Toggle side inspector card"
          >
            <Layers size={14} />
          </button>
        </HelpTooltip>

        <HelpTooltip
          title="Fine Step (+10ms)"
          body="Advance the playhead by exactly one 10ms Log-Mel spectrogram frame."
          align="right"
        >
          <button
            type="button"
            className="hud-tool-btn"
            disabled={!hasAudio}
            onClick={() => stepFrame(1, '10ms')}
            aria-label="Step 10ms"
          >
            <Diamond size={13} />
          </button>
        </HelpTooltip>

        <HelpTooltip title="Reset Zoom" body="Reset timeline zoom back to 1x full-clip framing." align="right">
          <button
            type="button"
            className="hud-tool-btn"
            onClick={() => setZoomLevel(1)}
            aria-label="Reset zoom"
          >
            <RotateCcw size={13} />
          </button>
        </HelpTooltip>

        <HelpTooltip
          title="Export Telemetry JSON"
          body="Download the current audio metadata, active frame RMS dB, and live 13-head ONNX scores as JSON."
          align="right"
        >
          <button
            id="export-tensors-btn"
            type="button"
            className="hud-tool-btn"
            disabled={!hasAudio}
            onClick={exportTelemetryJson}
            aria-label="Export telemetry JSON"
          >
            <Download size={14} />
          </button>
        </HelpTooltip>
      </div>
    </section>
  );
};
