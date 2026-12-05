import React, { useCallback, useRef, useState } from 'react';
import { HelpCircle } from 'lucide-react';

interface HelpTooltipProps {
  title: string;
  body: string;
  align?: 'left' | 'center' | 'right';
  placement?: 'top' | 'bottom';
  children?: React.ReactNode;
  showIcon?: boolean;
}

/**
 * Viewport-clamped hover + focus popover that never renders off the edge of the screen.
 */
export const HelpTooltip: React.FC<HelpTooltipProps> = ({
  title,
  body,
  placement = 'bottom',
  children,
  showIcon = false,
}) => {
  const wrapRef = useRef<HTMLSpanElement | null>(null);
  const [open, setOpen] = useState(false);
  const [coords, setCoords] = useState<{ top: number; left: number; placeTop: boolean }>({
    top: 0,
    left: 12,
    placeTop: placement === 'top',
  });

  const show = useCallback(() => {
    const el = wrapRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const popW = Math.min(248, window.innerWidth - 24);
    const pad = 12;
    const idealLeft = rect.left + rect.width / 2 - popW / 2;
    const clampedLeft = Math.max(pad, Math.min(window.innerWidth - popW - pad, idealLeft));

    const preferTop = placement === 'top' || rect.bottom + 120 > window.innerHeight;
    const top = preferTop ? Math.max(pad, rect.top - 8) : Math.min(window.innerHeight - pad, rect.bottom + 8);
    setCoords({ top, left: clampedLeft, placeTop: preferTop });
    setOpen(true);
  }, [placement]);

  const hide = useCallback(() => setOpen(false), []);

  return (
    <span
      ref={wrapRef}
      className="help-tip-wrap"
      onMouseEnter={show}
      onMouseLeave={hide}
      onFocus={show}
      onBlur={hide}
    >
      {children ? (
        children
      ) : (
        <button type="button" className="help-tip-trigger" aria-label={`Help: ${title}`}>
          <HelpCircle size={13} />
        </button>
      )}
      {children && showIcon && (
        <span className="help-tip-inline-dot" aria-hidden="true">
          <HelpCircle size={11} />
        </span>
      )}
      {open && (
        <span
          className={`help-tip-popover is-fixed ${coords.placeTop ? 'is-top' : 'is-bottom'}`}
          role="tooltip"
          style={{
            top: `${coords.top}px`,
            left: `${coords.left}px`,
          }}
        >
          <strong className="help-tip-title">{title}</strong>
          <span className="help-tip-body">{body}</span>
        </span>
      )}
    </span>
  );
};
