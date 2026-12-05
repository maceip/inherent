import React, { useRef, useState } from 'react';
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
  RotateCcw,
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
  const [fineStepRevealed, setFineStepRevealed] = useState(false);
  const longPressTimerRef = useRef<number | null>(null);
  const didLongPressRef = useRef(false);

  const isLayoutModified = zoomLevel !== 1 || !gridSnap || !showOverlays;
  const showZoomPill =
    (activeTab === 'end-to-end' || activeTab === 'stage1-subsampling') && zoomLevel !== 1;
  const zoomLabel = zoomLevel === 1 ? '1:1' : zoomLevel === 1.1 ? '1.1×' : '2×';

  const handleResetView = () => {
    setZoomLevel(1);
    setGridSnap(true);
    setShowOverlays(true);
    setFineStepRevealed(false);
  };

  const startStepLongPress = () => {
    didLongPressRef.current = false;
    if (longPressTimerRef.current !== null) window.clearTimeout(longPressTimerRef.current);
    longPressTimerRef.current = window.setTimeout(() => {
      didLongPressRef.current = true;
      setFineStepRevealed((v) => !v);
    }, 450);
  };

  const cancelStepLongPress = () => {
    if (longPressTimerRef.current !== null) {
      window.clearTimeout(longPressTimerRef.current);
      longPressTimerRef.current = null;
    }
  };

  const handleStepClick = (dir: -1 | 1, shiftKey: boolean) => {
    if (didLongPressRef.current) {
      didLongPressRef.current = false;
      return;
    }
    stepFrame(dir, shiftKey ? '10ms' : '40ms');
  };

  return (
    <footer
      className={`morph-dock-stage ${theme === 'dark' ? 'is-dark' : 'is-light'}`}
      aria-label="Compact Audio Control Dock"
    >
      <div className="morph-dock-pill compact-dock" data-active-tab={activeTab}>
        {/* 1. Record Mic */}
        <HelpTooltip
          title={isMicActive ? 'Stop Recording' : 'Record Mic'}
          body={
            isMicActive
              ? 'Click Stop to lock recording and run the EC2 13-head ONNX model.'
              : 'Record live audio from your mic and classify all 13 intent heads.'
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
            {isMicActive ? <MicOff size={13} /> : <Mic size={13} />}
            <span>{isMicActive ? 'Stop' : 'Mic'}</span>
            {isMicActive && (
              <span className="mic-level-meter" aria-hidden="true">
                <i style={{ width: `${Math.round(micInputLevel * 100)}%` }} />
              </span>
            )}
          </button>
        </HelpTooltip>

        {/* 2. Core Transport with Oversized Firefox-style Play Button */}
        <div className="dock-core-transport" role="group" aria-label="Playback controls">
          <HelpTooltip
            title="Step Back"
            body="Click: back 40ms. Long-press: reveal 10ms fine step."
            align="center"
            placement="top"
          >
            <button
              id="transport-step-back"
              type="button"
              className="transport-btn"
              disabled={!hasAudio}
              onPointerDown={startStepLongPress}
              onPointerUp={cancelStepLongPress}
              onPointerLeave={cancelStepLongPress}
              onClick={(e) => handleStepClick(-1, e.shiftKey)}
              aria-label="Step backward one frame"
            >
              <SkipBack size={13} fill="currentColor" />
            </button>
          </HelpTooltip>

          {/* Oversized Play/Pause Button protruding cleanly beyond the pill height */}
          <HelpTooltip
            title={isPlaying ? 'Pause' : 'Play'}
            body="Play or pause audio (Spacebar)."
            align="center"
            placement="top"
          >
            <button
              id="transport-play-pause"
              type="button"
              className={`transport-play-btn oversized-play ${isPlaying ? 'playing' : ''}`}
              disabled={!hasAudio && !isMicActive}
              onClick={() => void togglePlay()}
              aria-label={isPlaying ? 'Pause' : 'Play'}
            >
              {isPlaying ? (
                <Pause size={18} fill="currentColor" strokeWidth={2.4} />
              ) : (
                <Play size={18} fill="currentColor" strokeWidth={2} style={{ marginLeft: 2 }} />
              )}
            </button>
          </HelpTooltip>

          <HelpTooltip
            title="Stop"
            body="Stop playback and rewind to 00:00.00."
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
            body="Click: forward 40ms. Long-press: reveal 10ms fine step."
            align="center"
            placement="top"
          >
            <button
              id="transport-step-forward"
              type="button"
              className="transport-btn"
              disabled={!hasAudio}
              onPointerDown={startStepLongPress}
              onPointerUp={cancelStepLongPress}
              onPointerLeave={cancelStepLongPress}
              onClick={(e) => handleStepClick(1, e.shiftKey)}
              aria-label="Step forward one frame"
            >
              <SkipForward size={13} fill="currentColor" />
            </button>
          </HelpTooltip>
        </div>

        {/* 3. Dynamic Fine-Step Slot (ONLY expands on long-press of Step Back/Forward) */}
        <MorphSlot visible={fineStepRevealed} maxWidthPx={44}>
          <HelpTooltip
            title="Fine Step (+10ms)"
            body="Step forward 10ms (1 mel frame). Long-press Step again to hide."
            align="center"
            placement="top"
          >
            <button
              id="dock-fine-step"
              type="button"
              className="dock-tool-btn active"
              disabled={!hasAudio}
              onClick={() => stepFrame(1, '10ms')}
              aria-label="Fine step 10ms"
            >
              <Diamond size={13} />
            </button>
          </HelpTooltip>
        </MorphSlot>

        {/* 4. Dynamic Zoom Ratio Slot (ONLY expands when zoomed > 1:1 on Flow/Stage 1) */}
        <MorphSlot visible={showZoomPill} maxWidthPx={108}>
          <div className="dock-inline-group">
            <button
              id="dock-zoom-out"
              type="button"
              className="dock-tool-btn"
              onClick={() => setZoomLevel(zoomLevel === 2 ? 1.1 : 1)}
              aria-label="Zoom out"
            >
              <ZoomOut size={13} />
            </button>
            <button
              id="dock-zoom-ratio"
              type="button"
              className="dock-ratio-pill active"
              onClick={cycleZoomLevel}
              aria-label="Cycle zoom ratio"
            >
              {zoomLabel}
            </button>
            <button
              id="dock-zoom-in"
              type="button"
              className="dock-tool-btn"
              onClick={() => setZoomLevel(2)}
              aria-label="Zoom in"
            >
              <ZoomIn size={13} />
            </button>
          </div>
        </MorphSlot>

        {/* 5. Dynamic Reset Layout Pill (ONLY expands when zoom/grid/overlays were modified) */}
        <MorphSlot visible={isLayoutModified} maxWidthPx={86}>
          <button
            id="dock-reset-view"
            type="button"
            className="dock-reset-pill"
            onClick={handleResetView}
            aria-label="Reset layout"
          >
            <RotateCcw size={11} />
            <span>Reset</span>
          </button>
        </MorphSlot>

        {/* 6. Compact Timecode */}
        <HelpTooltip
          title="Timecode"
          body={`Mel Frame #${activeMelFrame} · Duration ${formatTimecode(duration)}`}
          align="center"
          placement="top"
        >
          <output id="transport-timecode" className="transport-timecode compact-tc" aria-live="off">
            {formatTimecode(currentTime)}
          </output>
        </HelpTooltip>

        {/* 7. Hamburger Menu (holds Zoom, Speed, Loop, Grid, Layers, Download, Clear) */}
        <div className="dock-menu-wrap">
          <HelpTooltip
            title="More Controls"
            body="Zoom, playback speed, loop, grid snap, side card, export JSON, and clear audio."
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
                <strong>Controls &amp; View</strong>
                <span className="mono-tabular">{formatTimecode(duration)}</span>
              </div>
              {statusMessage && <p className="dock-up-status">{statusMessage}</p>}

              <div className="dock-menu-row">
                <span>Speed</span>
                <div className="dock-mini-seg">
                  {([0.5, 1, 2] as PlaybackRate[]).map((r) => (
                    <button
                      key={r}
                      type="button"
                      className={playbackRate === r ? 'active' : ''}
                      onClick={() => setPlaybackRate(r)}
                    >
                      {r}x
                    </button>
                  ))}
                </div>
              </div>

              {(activeTab === 'end-to-end' || activeTab === 'stage1-subsampling') && (
                <div className="dock-menu-row">
                  <span>Zoom</span>
                  <div className="dock-mini-seg">
                    {([1, 1.1, 2] as const).map((z) => (
                      <button
                        key={z}
                        type="button"
                        className={zoomLevel === z ? 'active' : ''}
                        onClick={() => setZoomLevel(z)}
                      >
                        {z === 1 ? '1:1' : `${z}×`}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              <button
                type="button"
                className={`view-toggle-row ${loopEnabled ? 'active' : ''}`}
                onClick={() => setLoopEnabled((v) => !v)}
              >
                <span className="view-toggle-left">
                  <Repeat size={13} />
                  <span>Loop Playback</span>
                </span>
                <span className="mono-tabular">{loopEnabled ? 'ON' : 'OFF'}</span>
              </button>

              {activeTab !== 'output-ctc-lattice' && (
                <>
                  <button
                    id="grid-snap-btn"
                    type="button"
                    className={`view-toggle-row ${gridSnap ? 'active' : ''}`}
                    onClick={() => setGridSnap((v) => !v)}
                  >
                    <span className="view-toggle-left">
                      <Grid size={13} />
                      <span>40ms Grid Snap</span>
                    </span>
                    <span className="mono-tabular">{gridSnap ? 'ON' : 'OFF'}</span>
                  </button>

                  <button
                    id="layer-overlay-btn"
                    type="button"
                    className={`view-toggle-row ${showOverlays ? 'active' : ''}`}
                    onClick={() => setShowOverlays((v) => !v)}
                  >
                    <span className="view-toggle-left">
                      <Layers size={13} />
                      <span>Side Telemetry Card</span>
                    </span>
                    <span className="mono-tabular">{showOverlays ? 'ON' : 'OFF'}</span>
                  </button>
                </>
              )}

              <button
                id="export-tensors-btn"
                type="button"
                className="view-toggle-row"
                disabled={!hasAudio}
                onClick={() => {
                  exportTelemetryJson();
                  setDockMenuOpen(false);
                }}
              >
                <span className="view-toggle-left">
                  <Download size={13} />
                  <span>Download Telemetry JSON</span>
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
                  <span>Clear Audio</span>
                </span>
              </button>
            </div>
          )}
        </div>
      </div>
    </footer>
  );
};
