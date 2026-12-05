import React from 'react';
import {
  Mic,
  MicOff,
  Pause,
  Play,
  Repeat,
  SkipBack,
  SkipForward,
  Square,
  Trash2,
} from 'lucide-react';
import { formatTimecode } from '../dsp/conformerEngine';
import type { ConformerInspectorController } from '../hooks/useConformerInspector';
import type { PlaybackRate } from '../types/conformer';
import { HelpTooltip } from './HelpTooltip';

interface TransportHudProps {
  inspector: ConformerInspectorController;
  theme: 'light' | 'dark';
}

/**
 * Full-width docked bottom transport bar (pro-audio workstation pattern):
 * Left: Record Mic + Clear + Live Status
 * Center: Step Back, Play/Pause, Stop, Step Forward, Loop
 * Right: Speed selector + Monospace Timecode
 */
export const TransportHud: React.FC<TransportHudProps> = ({ inspector, theme }) => {
  const {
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
    activeMelFrame,
    statusMessage,
  } = inspector;

  return (
    <footer
      className={`transport-dock ${theme === 'dark' ? 'is-dark' : 'is-light'}`}
      aria-label="Audio Playback and Recording Bar"
    >
      {/* Left: Mic Record + Clear + Status */}
      <div className="dock-left">
        <HelpTooltip
          title={isMicActive ? 'Stop Recording' : 'Record Microphone'}
          body={
            isMicActive
              ? 'Click Stop to lock your recording, then press Play (Space) to listen back and inspect live ONNX tensors.'
              : 'Click to record live audio from your microphone. Speak, then click Stop (or Play) to listen back.'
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
            <span>{isMicActive ? 'Stop' : 'Record'}</span>
            {isMicActive && (
              <span className="mic-level-meter" aria-hidden="true">
                <i style={{ width: `${Math.round(micInputLevel * 100)}%` }} />
              </span>
            )}
          </button>
        </HelpTooltip>

        {hasAudio && !isMicActive && (
          <HelpTooltip
            title="Clear Audio"
            body="Clear the current recording or loaded audio clip."
            align="left"
            placement="top"
          >
            <button
              id="clear-audio-btn"
              type="button"
              className="transport-btn"
              onClick={clearAudio}
              aria-label="Clear audio"
            >
              <Trash2 size={13} />
            </button>
          </HelpTooltip>
        )}

        {statusMessage && (
          <span className="dock-status-text" role="status" title={statusMessage}>
            {statusMessage}
          </span>
        )}
      </div>

      {/* Center: Core Playback Controls */}
      <div className="dock-center" role="group" aria-label="Playback controls">
        <HelpTooltip
          title="Step Back"
          body="Move playhead back 40ms (1 stride frame). Hold Shift to step 10ms."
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
            <SkipBack size={14} fill="currentColor" />
          </button>
        </HelpTooltip>

        <HelpTooltip
          title={isPlaying ? 'Pause Playback' : 'Play Audio'}
          body={
            hasAudio || isMicActive
              ? 'Play or pause audio (Spacebar). If Mic is recording, Play stops recording and plays it back.'
              : 'Record with Mic or choose a preset / upload WAV first.'
          }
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
              <Pause size={15} fill="currentColor" strokeWidth={2.2} />
            ) : (
              <Play size={15} fill="currentColor" strokeWidth={2} style={{ marginLeft: 1.5 }} />
            )}
          </button>
        </HelpTooltip>

        <HelpTooltip
          title="Stop & Rewind"
          body="Stop playback and return the playhead to 00:00.00."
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
            <Square size={11} fill="currentColor" />
          </button>
        </HelpTooltip>

        <HelpTooltip
          title="Step Forward"
          body="Move playhead forward 40ms (1 stride frame). Hold Shift to step 10ms."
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
            <SkipForward size={14} fill="currentColor" />
          </button>
        </HelpTooltip>

        <HelpTooltip
          title="Loop Playback"
          body="Repeat playback continuously from the start when reaching the end."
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
      </div>

      {/* Right: Playback Speed + Timecode */}
      <div className="dock-right">
        <HelpTooltip
          title="Playback Speed"
          body="Slow down to 0.5x to inspect fast phonetic transitions, or speed up to 2x."
          align="right"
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
          title="Playhead Timecode"
          body={`Current position / clip duration. Active Mel Frame #${activeMelFrame} (10ms hop).`}
          align="right"
          placement="top"
        >
          <output id="transport-timecode" className="transport-timecode" aria-live="off">
            {formatTimecode(currentTime)}
            <span className="timecode-duration"> / {formatTimecode(duration)}</span>
          </output>
        </HelpTooltip>
      </div>
    </footer>
  );
};
