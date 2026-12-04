import React from 'react';
import {
  Diamond,
  Download,
  Grid,
  Layers,
  Pause,
  Play,
  Repeat,
  Settings,
  SkipBack,
  SkipForward,
  SlidersHorizontal,
  Square,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { formatTimecode } from '../dsp/conformerEngine';
import type { ConformerInspectorController } from '../hooks/useConformerInspector';
import type { PlaybackRate } from '../types/conformer';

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
    activeEncoderFrame,
    statusMessage,
  } = inspector;

  return (
    <section
      className={`transport-hud-bar ${theme === 'dark' ? 'is-dark' : 'is-light'}`}
      aria-label="Audio Transport and Telemetry Toolbar"
    >
      {/* Floating Dark Pill Transport Controller (#1F242D) */}
      <div className="transport-pill" role="group" aria-label="Playback controls">
        <button
          id="transport-step-back"
          type="button"
          className="transport-btn"
          onClick={(e) => stepFrame(-1, e.shiftKey ? '10ms' : '40ms')}
          title="Step Back 40ms encoder frame (Shift+Click: 10ms mel frame)"
          aria-label="Step backward one frame"
        >
          <SkipBack size={13} fill="currentColor" />
        </button>

        <button
          id="transport-play-pause"
          type="button"
          className={`transport-play-btn ${isPlaying ? 'playing' : ''}`}
          onClick={togglePlay}
          title={isPlaying ? 'Pause (Space)' : 'Play (Space)'}
          aria-label={isPlaying ? 'Pause' : 'Play'}
        >
          {isPlaying ? (
            <Pause size={14} fill="currentColor" strokeWidth={2.2} />
          ) : (
            <Play size={14} fill="currentColor" strokeWidth={2} style={{ marginLeft: 1.5 }} />
          )}
        </button>

        <button
          id="transport-stop"
          type="button"
          className="transport-btn"
          onClick={stop}
          title="Stop and return playhead to 00:00.00"
          aria-label="Stop"
        >
          <Square size={11} fill="currentColor" />
        </button>

        <button
          id="transport-step-forward"
          type="button"
          className="transport-btn"
          onClick={(e) => stepFrame(1, e.shiftKey ? '10ms' : '40ms')}
          title="Step Forward 40ms encoder frame (Shift+Click: 10ms mel frame)"
          aria-label="Step forward one frame"
        >
          <SkipForward size={13} fill="currentColor" />
        </button>

        <span className="transport-divider" aria-hidden="true" />

        <button
          type="button"
          className={`transport-btn ${loopEnabled ? 'active' : ''}`}
          onClick={() => setLoopEnabled((v) => !v)}
          title="Toggle continuous loop"
          aria-label="Toggle loop"
        >
          <Repeat size={13} />
        </button>

        <div className="speed-select-wrap" title="Playback Speed">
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

        <span className="transport-divider" aria-hidden="true" />

        <output
          id="transport-timecode"
          className="transport-timecode"
          aria-live="off"
          title={`Encoder Frame #${activeEncoderFrame} (${(activeEncoderFrame * 40).toFixed(0)}ms buffer)`}
        >
          {formatTimecode(currentTime)}
          {!compactTimecode && (
            <span className="timecode-duration"> / {formatTimecode(duration)}</span>
          )}
        </output>
      </div>

      {statusMessage && (
        <span className="transport-status-pill" role="status">
          {statusMessage}
        </span>
      )}

      {/* Right-Side Studio Toolbar Icons */}
      <div className="hud-right-tools" role="toolbar" aria-label="Canvas display controls">
        <button
          type="button"
          className="hud-tool-btn"
          onClick={() => setZoomLevel(zoomLevel === 2 ? 1.1 : 1)}
          title="Zoom out timeline"
          aria-label="Zoom out"
        >
          <ZoomOut size={14} />
        </button>

        <button
          type="button"
          className="hud-tool-btn"
          onClick={() => setZoomLevel(zoomLevel === 1 ? 1.1 : 2)}
          title="Zoom in timeline"
          aria-label="Zoom in"
        >
          <ZoomIn size={14} />
        </button>

        <button
          id="zoom-1-1-btn"
          type="button"
          className={`hud-zoom-pill ${zoomLevel === 1.1 ? 'active' : ''}`}
          onClick={() => setZoomLevel(zoomLevel === 1.1 ? 1 : 1.1)}
          title="1.1x precision zoom"
        >
          1.1
        </button>

        <button
          id="zoom-2x-btn"
          type="button"
          className={`hud-zoom-pill ${zoomLevel === 2 ? 'active' : ''}`}
          onClick={() => setZoomLevel(zoomLevel === 2 ? 1 : 2)}
          title="2x macro zoom"
        >
          2x
        </button>

        <span className="hud-tool-sep" aria-hidden="true" />

        <button
          id="grid-snap-btn"
          type="button"
          className={`hud-tool-btn ${gridSnap ? 'active' : ''}`}
          onClick={() => setGridSnap((v) => !v)}
          title={gridSnap ? 'Grid snap ON (40ms strided frames)' : 'Grid snap OFF (free scrub)'}
          aria-pressed={gridSnap}
          aria-label="Toggle grid snap"
        >
          <Grid size={14} />
        </button>

        <button
          id="layer-overlay-btn"
          type="button"
          className={`hud-tool-btn ${showOverlays ? 'active' : ''}`}
          onClick={() => setShowOverlays((v) => !v)}
          title={showOverlays ? 'Hide floating telemetry card' : 'Show floating telemetry card'}
          aria-pressed={showOverlays}
          aria-label="Toggle layer overlays"
        >
          <Layers size={14} />
        </button>

        <button
          type="button"
          className="hud-tool-btn"
          onClick={() => stepFrame(1, '10ms')}
          title="Fine step +10ms Mel frame"
          aria-label="Step 10ms"
        >
          <Diamond size={13} />
        </button>

        <button
          type="button"
          className="hud-tool-btn"
          onClick={() => setZoomLevel(1)}
          title="Reset view framing"
          aria-label="View settings"
        >
          <Settings size={14} />
        </button>

        <button
          id="export-tensors-btn"
          type="button"
          className="hud-tool-btn"
          onClick={exportTelemetryJson}
          title="Export active frame tensor telemetry as JSON"
          aria-label="Export tensors JSON"
        >
          <Download size={14} />
        </button>

        <button
          type="button"
          className="hud-tool-btn"
          onClick={() => setShowOverlays((v) => !v)}
          title="Toggle inspector panel visibility"
          aria-label="Toggle panel"
        >
          <SlidersHorizontal size={13} />
        </button>
      </div>
    </section>
  );
};
