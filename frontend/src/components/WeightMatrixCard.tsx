import React, { useState } from 'react';

interface WeightMatrixCardProps {
  title: string;
  matrix: number[][];
  footerMeta?: string;
  variant: 'live-tensor' | 'conv2d-kernel';
  activeFrame: number;
  blockIndex: number;
}

/**
 * Map numerical weight [0..99] into the exact Reference Image 1 & 4 studio heatmap palette:
 * - High weights (>= 74): vivid magenta (#D946EF / #E879F9) with dark crisp readout
 * - Mid-high weights (45..73): electric cyan / teal (#22D3EE / #2DD4BF / #38BDF8)
 * - Mid-low weights (22..44): muted aqua / soft rose-lavender transition
 * - Low weights (< 22): warm amber / ochre (#D97706 / #D4A04B)
 */
function getCellStyle(val: number, rowIdx: number, totalRows: number, colIdx: number) {
  // Highlight strong diagonal / high-activation hotspots in magenta like Ref Image 1 & 4
  if (val >= 72) {
    return {
      bg: '#D946EF',
      glow: '0 0 8px rgba(217, 70, 239, 0.45)',
      fg: '#18181B',
    };
  }
  if (val >= 58 && (rowIdx + colIdx) % 3 === 0) {
    return {
      bg: '#E879F9',
      glow: '0 0 6px rgba(232, 121, 249, 0.35)',
      fg: '#18181B',
    };
  }
  // Bottom low-weight ochre/amber band matching Ref Image 4
  if (rowIdx >= totalRows - 2 && val < 28) {
    return {
      bg: val < 10 ? '#D99B43' : '#C98A32',
      glow: 'none',
      fg: '#1E1B18',
    };
  }
  if (rowIdx >= totalRows - 3 && val >= 28 && val < 44) {
    return {
      bg: '#D4949B',
      glow: 'none',
      fg: '#18181B',
    };
  }
  if (val >= 46) {
    return {
      bg: '#22D3EE',
      glow: 'none',
      fg: '#0F172A',
    };
  }
  if (val >= 32) {
    return {
      bg: '#38BDF8',
      glow: 'none',
      fg: '#0F172A',
    };
  }
  if (val >= 20) {
    return {
      bg: '#2DD4BF',
      glow: 'none',
      fg: '#0F172A',
    };
  }
  if (val >= 12) {
    return {
      bg: '#67E8F9',
      glow: 'none',
      fg: '#0F172A',
    };
  }
  return {
    bg: '#D97706',
    glow: 'none',
    fg: '#18181B',
  };
}

export const WeightMatrixCard: React.FC<WeightMatrixCardProps> = ({
  title,
  matrix,
  footerMeta,
  variant,
  activeFrame,
  blockIndex,
}) => {
  const [hoveredCell, setHoveredCell] = useState<{ r: number; c: number; v: number } | null>(null);
  const cols = matrix[0]?.length ?? 8;
  const rows = matrix.length;

  return (
    <aside
      className={`floating-telemetry-card matrix-card variant-${variant}`}
      aria-label={title}
    >
      <div className="telemetry-card-header">
        <h2 className="telemetry-card-title">{title}</h2>
      </div>

      <div
        className="weight-matrix-grid"
        style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}
      >
        {matrix.map((row, r) =>
          row.map((val, c) => {
            const style = getCellStyle(val, r, rows, c);
            return (
              <div
                key={`${r}-${c}`}
                className="weight-cell"
                style={{
                  backgroundColor: style.bg,
                  color: style.fg,
                  boxShadow: style.glow,
                }}
                onMouseEnter={() => setHoveredCell({ r, c, v: val })}
                onMouseLeave={() => setHoveredCell(null)}
                title={`Row ${r}, Col ${c} — Weight: ${(val / 100).toFixed(2)} (Frame ${activeFrame}, Block ${String(blockIndex + 1).padStart(2, '0')})`}
              >
                {val}
              </div>
            );
          }),
        )}
      </div>

      <div className="weight-legend-row">
        <span className="weight-legend-pill high">
          <i className="legend-swatch magenta" />
          HIGH WEIGHT
        </span>
        <span className="weight-legend-pill low">
          <i className="legend-swatch emerald" />
          LOW WEIGHT
        </span>
      </div>

      {(footerMeta || hoveredCell) && (
        <div className="telemetry-card-footer">
          {hoveredCell ? (
            <span className="mono-tabular">
              W[{hoveredCell.r},{hoveredCell.c}] = {(hoveredCell.v / 100).toFixed(2)} | Frame #{activeFrame}
            </span>
          ) : (
            <span className="mono-tabular">{footerMeta}</span>
          )}
        </div>
      )}
    </aside>
  );
};
