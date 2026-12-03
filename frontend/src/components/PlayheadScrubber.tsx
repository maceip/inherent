import React, { useCallback, useRef } from 'react';

interface PlayheadScrubberProps {
  /** Normalized playhead position [0..1] across the track container */
  progress: number;
  /** Callback invoked on click or 60fps drag */
  onSeek: (progress: number) => void;
  /** Optional left/right pixel insets if lanes have padding */
  leftInsetPx?: number;
  rightInsetPx?: number;
  /** Optional label shown in aria */
  frameLabel?: string;
}

export const PlayheadScrubber: React.FC<PlayheadScrubberProps> = ({
  progress,
  onSeek,
  leftInsetPx = 0,
  rightInsetPx = 0,
  frameLabel,
}) => {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const draggingRef = useRef(false);

  const computeProgress = useCallback(
    (clientX: number) => {
      const el = trackRef.current;
      if (!el) return progress;
      const rect = el.getBoundingClientRect();
      const usableLeft = rect.left + leftInsetPx;
      const usableWidth = Math.max(1, rect.width - leftInsetPx - rightInsetPx);
      return Math.max(0, Math.min(1, (clientX - usableLeft) / usableWidth));
    },
    [leftInsetPx, rightInsetPx, progress],
  );

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    draggingRef.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    onSeek(computeProgress(e.clientX));
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    onSeek(computeProgress(e.clientX));
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    draggingRef.current = false;
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      // Ignore if pointer capture already released
    }
  };

  const clamped = Math.max(0, Math.min(1, progress));
  const leftCss =
    leftInsetPx === 0 && rightInsetPx === 0
      ? `${(clamped * 100).toFixed(4)}%`
      : `calc(${leftInsetPx}px + (100% - ${leftInsetPx + rightInsetPx}px) * ${clamped.toFixed(4)})`;

  return (
    <div
      ref={trackRef}
      className="playhead-overlay"
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
      role="slider"
      aria-label={frameLabel || 'Conformer timeline playhead scrubber'}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(clamped * 100)}
      tabIndex={0}
    >
      <div className="playhead-rail" style={{ left: leftCss }}>
        <div className="playhead-diamond" title="Drag to scrub encoder frames at 60fps" />
        <div className="playhead-line" />
      </div>
    </div>
  );
};
