import React from 'react';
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
 * Accessible hover + focus popover explaining what a component does and how to use it.
 * Wraps either an existing control (children) or renders a compact (?) help badge.
 */
export const HelpTooltip: React.FC<HelpTooltipProps> = ({
  title,
  body,
  align = 'center',
  placement = 'bottom',
  children,
  showIcon = false,
}) => {
  return (
    <span className={`help-tip-wrap align-${align} place-${placement}`}>
      {children ? (
        children
      ) : (
        <button
          type="button"
          className="help-tip-trigger"
          aria-label={`Help: ${title}`}
        >
          <HelpCircle size={13} />
        </button>
      )}
      {children && showIcon && (
        <span className="help-tip-inline-dot" aria-hidden="true">
          <HelpCircle size={11} />
        </span>
      )}
      <span className="help-tip-popover" role="tooltip">
        <strong className="help-tip-title">{title}</strong>
        <span className="help-tip-body">{body}</span>
      </span>
    </span>
  );
};
