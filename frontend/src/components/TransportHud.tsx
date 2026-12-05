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
  Upload,
  Volume2,
  VolumeX,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { formatTimecode } from '../dsp/conformerEngine';
import type { ConformerInspectorController } from '../hooks/useConformerInspector';
import type { PlaybackRate } from '../types/conformer';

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
    isMuted,
    toggleMute,
    zoomLevel,
    setZoomLevel,
    cycleZoomLevel,
    gridSnap,
    setGridSnap,
    showOverlays,
    setShowOverlays,
    loadWavFile,
    exportAudioWav,
    exportTelemetryJson,
    onnxStatus,
    onnxPreference,
    setOnnxPreference,
    statusMessage,
    showDemoOnboarding,
    dismissDemoOnboarding,
  } = inspector;

  const [dockMenuOpen, setDockMenuOpen] = useState(false);
  const [fineStepRevealed, setFineStepRevealed] = useState(false);
  const longPressTimerRef = useRef<number | null>(null);
  const didLongPressRef = useRef(false);
  const dockFileInputRef = useRef<HTMLInputElement | null>(null);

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
    <>
      {showDemoOnboarding && (
        <div
          className="demo-onboarding-backdrop"
          onClick={dismissDemoOnboarding}
          aria-hidden="true"
        />
      )}
      <footer
        className={`morph-dock-stage ${theme === 'dark' ? 'is-dark' : 'is-light'} ${showDemoOnboarding ? 'is-onboarding-active' : ''}`}
        aria-label="Compact Audio Control Dock"
      >
        {showDemoOnboarding && (
          <div
            className="demo-spotlight-callout"
            role="dialog"
            aria-label="Demo Playback Walkthrough"
          >
            <div className="demo-spotlight-head">
              <strong>Press Play to run one live pass</strong>
              <button
                type="button"
                className="demo-spotlight-dismiss"
                onClick={dismissDemoOnboarding}
                aria-label="Dismiss walkthrough"
              >
                ×
              </button>
            </div>
            <p>
              Runs <code>inherent.onnx</code> locally on this clip and streams real-time telemetry
              across this view. Audio starts muted and stops automatically after one pass.
            </p>
            <span className="demo-spotlight-arrow" aria-hidden="true" />
          </div>
        )}
        <div
          className={`morph-dock-pill compact-dock ${showDemoOnboarding ? 'is-onboarding-spotlight' : ''}`}
          data-active-tab={activeTab}
        >
        {/* 1. Record Mic */}
        <button
          id="live-mic-btn"
          type="button"
          className={`dock-record-btn ${isMicActive ? 'recording' : ''}`}
          onClick={() => void toggleMicrophone()}
          aria-label={isMicActive ? 'Stop microphone recording' : 'Record microphone'}
        >
          {isMicActive ? <MicOff size={13} /> : <Mic size={13} />}
          <span>{isMicActive ? 'Stop' : 'Mic'}</span>
          {isMicActive && (
            <span className="mic-level-meter" aria-hidden="true">
              <i style={{ width: `${Math.round(micInputLevel * 100)}%` }} />
            </span>
          )}
        </button>

        {/* 2. Core Transport with Solid Opaque Oversized Play Button */}
        <div className="dock-core-transport" role="group" aria-label="Playback controls">
          <button
            id="transport-step-back"
            type="button"
            className="transport-btn"
            disabled={!hasAudio}
            onPointerDown={startStepLongPress}
            onPointerUp={cancelStepLongPress}
            onPointerLeave={cancelStepLongPress}
            onClick={(e) => handleStepClick(-1, e.shiftKey)}
            aria-label="Step backward one frame (long-press for 10ms fine step)"
          >
            <SkipBack size={13} fill="currentColor" />
          </button>

          <button
            id="transport-play-pause"
            type="button"
            className={`transport-play-btn oversized-play ${isPlaying ? 'playing' : ''} ${showDemoOnboarding ? 'is-spotlight-target' : ''}`}
            disabled={!hasAudio && !isMicActive}
            onClick={() => void togglePlay()}
            aria-label={isPlaying ? 'Pause' : 'Play'}
          >
            {isPlaying ? (
              <Pause size={15} fill="currentColor" strokeWidth={2.4} />
            ) : (
              <Play size={15} fill="currentColor" strokeWidth={2} style={{ marginLeft: 1.5 }} />
            )}
          </button>

          <button
            id="transport-stop"
            type="button"
            className="transport-btn"
            disabled={!hasAudio && !isMicActive}
            onClick={stop}
            aria-label="Stop"
          >
            <Square size={10} fill="currentColor" />
          </button>

          <button
            id="transport-step-forward"
            type="button"
            className="transport-btn"
            disabled={!hasAudio}
            onPointerDown={startStepLongPress}
            onPointerUp={cancelStepLongPress}
            onPointerLeave={cancelStepLongPress}
            onClick={(e) => handleStepClick(1, e.shiftKey)}
            aria-label="Step forward one frame (long-press for 10ms fine step)"
          >
            <SkipForward size={13} fill="currentColor" />
          </button>

          <button
            id="transport-mute-btn"
            type="button"
            className={`transport-btn ${isMuted ? 'is-muted' : ''}`}
            onClick={toggleMute}
            aria-pressed={isMuted}
            aria-label={isMuted ? 'Unmute audio' : 'Mute audio'}
          >
            {isMuted ? <VolumeX size={14} /> : <Volume2 size={14} />}
          </button>
        </div>

        {/* 3. Dynamic Fine-Step Slot (ONLY expands on long-press of Step Back/Forward) */}
        <MorphSlot visible={fineStepRevealed} maxWidthPx={44}>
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
        <output id="transport-timecode" className="transport-timecode compact-tc" aria-live="off">
          {formatTimecode(currentTime)}
        </output>

        {/* 7. Hamburger Menu (holds Zoom, Speed, Loop, Grid, Layers, Download, Clear) */}
        <div className="dock-menu-wrap">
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

          {dockMenuOpen && (
            <div className="dock-up-popover" role="dialog" aria-label="Control Dock Menu">
              <div className="dock-up-head">
                <strong>Controls &amp; View</strong>
                <span className="mono-tabular">{formatTimecode(duration)}</span>
              </div>
              {statusMessage && <p className="dock-up-status">{statusMessage}</p>}

              <div className="dock-menu-row">
                <span>Engine</span>
                <div className="dock-mini-seg">
                  {(['auto', 'webgpu', 'wasm'] as const).map((pref) => (
                    <button
                      key={pref}
                      type="button"
                      disabled={pref === 'webgpu' && !onnxStatus.hasWebGpu}
                      className={onnxPreference === pref ? 'active' : ''}
                      onClick={() => setOnnxPreference(pref)}
                    >
                      {pref === 'auto' ? 'Auto' : pref === 'webgpu' ? 'GPU' : 'WASM'}
                    </button>
                  ))}
                </div>
              </div>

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

              <input
                ref={dockFileInputRef}
                type="file"
                accept="audio/wav,audio/*,.json,application/json"
                className="sr-only"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void loadWavFile(f);
                  e.target.value = '';
                  setDockMenuOpen(false);
                }}
              />

              <button
                id="wav-upload-btn"
                type="button"
                className="view-toggle-row"
                onClick={() => dockFileInputRef.current?.click()}
              >
                <span className="view-toggle-left">
                  <Upload size={13} />
                  <span>Upload WAV / JSON</span>
                </span>
              </button>

              <button
                id="export-wav-btn"
                type="button"
                className="view-toggle-row"
                disabled={!hasAudio}
                onClick={() => {
                  exportAudioWav();
                  setDockMenuOpen(false);
                }}
              >
                <span className="view-toggle-left">
                  <Download size={13} />
                  <span>Export to WAV</span>
                </span>
              </button>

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
                  <span>Export Telemetry JSON</span>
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
    </>
  );
};
