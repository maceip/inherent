/**
 * Authentic macOS Dock Genie Effect — Reverse (Restore: progress 1 -> 0 over 500ms linear).
 *
 * Implements:
 * 1. Dock logarithmic phase scheduling (bendLength, slideLength, acos reach alignment)
 *    with half-cosine easing for both bend and slide.
 * 2. Adaptive recursive cosine-funnel subdivision (0.6pt flatness tolerance, 8pt min step,
 *    128pt straightness start, max 64 splits).
 * 3. Heckbert projective square-to-quad homography rendered via DOM strip clones + CSS matrix3d,
 *    with 0.5px seam padding and a 20ms cross-fade to the live window at completion.
 */

export interface GenieRect {
  left: number;
  top: number;
  width: number;
  height: number;
}

export interface GenieMeshRow {
  /** Window-local Y coordinate (0..win.height) */
  winY: number;
  /** Screen-space X of left edge */
  screenLeftX: number;
  /** Screen-space X of right edge */
  screenRightX: number;
  /** Screen-space Y of this row */
  screenY: number;
}

const easeCosine = (t: number): number => 0.5 - 0.5 * Math.cos(Math.PI * t);
const clamp01 = (t: number): number => (t < 0 ? 0 : t > 1 ? 1 : t);

/**
 * Compute adaptive macOS Dock Genie mesh rows for a bottom-edge Dock slot.
 * progress = 0 is the fully open window; progress = 1 is collapsed inside the Dock slot.
 */
export function computeGenieMesh(
  progress: number,
  win: GenieRect,
  slot: GenieRect,
): GenieMeshRow[] {
  const p = clamp01(progress);
  const winBottom = win.top + win.height;
  const slotBottom = slot.top + slot.height;

  const gap = Math.max(0, slot.top - winBottom);
  const travel = Math.max(1, slotBottom - win.top);
  const overlap = Math.max(0, winBottom - slot.top);

  const dLeft = Math.abs(slot.left - win.left);
  const dRight = Math.abs(slot.left + slot.width - (win.left + win.width));
  const sideways = Math.max((dLeft + dRight) / 8, 2 * overlap, 1);

  const bendLength = Math.max(50, Math.trunc(Math.log(sideways / 2 + 1)) * 50);
  const slideLength = Math.max(50, Math.trunc(Math.log(travel / 2 + 1)) * 50);

  const ratio = clamp01((2 * gap) / travel);
  const reach = slideLength * (Math.acos(1 - ratio) / Math.PI);
  const narrow = Math.max(bendLength, reach, 1);
  const lead = Math.max(bendLength - reach, 0);

  const along = (slideLength + lead) * p;
  const bent = easeCosine(clamp01(along / narrow));
  const slid = easeCosine(clamp01((along - lead) / slideLength));

  const funnelSpan = Math.max(1, slot.top - win.top);
  const winRight = win.left + win.width;
  const slotRight = slot.left + slot.width;

  const evalRow = (u: number): GenieMeshRow => {
    const winY = u * win.height;
    const wy = win.top + winY;
    const rawSy = wy + slid * travel;
    const screenY = Math.min(rawSy, slotBottom);
    const v = clamp01((screenY - win.top) / funnelSpan);
    const funnel = easeCosine(v) * bent;
    return {
      winY,
      screenLeftX: win.left + (slot.left - win.left) * funnel,
      screenRightX: winRight + (slotRight - winRight) * funnel,
      screenY,
    };
  };

  // Adaptive recursive subdivision matching the Dock's thresholds (0.6pt tolerance, 8pt min, 128pt check, 64 splits)
  const us: number[] = [0, 1];
  let splits = 0;

  const subdivide = (u0: number, r0: GenieMeshRow, u1: number, r1: GenieMeshRow) => {
    if (splits >= 64) return;
    const segH = Math.abs(r1.screenY - r0.screenY);
    const winSegH = Math.abs(r1.winY - r0.winY);
    if (winSegH <= 8 || segH <= 8) return;

    const uMid = (u0 + u1) * 0.5;
    const rMid = evalRow(uMid);

    let needSplit = segH > 128;
    if (!needSplit) {
      const linL = (r0.screenLeftX + r1.screenLeftX) * 0.5;
      const linR = (r0.screenRightX + r1.screenRightX) * 0.5;
      const err = Math.max(Math.abs(rMid.screenLeftX - linL), Math.abs(rMid.screenRightX - linR));
      if (err > 0.6) {
        needSplit = true;
      }
    }

    if (needSplit) {
      splits++;
      us.push(uMid);
      subdivide(u0, r0, uMid, rMid);
      subdivide(uMid, rMid, u1, r1);
    }
  };

  const rStart = evalRow(0);
  const rEnd = evalRow(1);
  subdivide(0, rStart, 1, rEnd);

  // Add split row where window crosses slot.top if partially inside the slot
  const slideOffset = slid * travel;
  if (slideOffset > gap && slideOffset < travel) {
    const uEdge = clamp01((slot.top - win.top - slideOffset) / Math.max(1, win.height));
    if (uEdge > 0.01 && uEdge < 0.99) {
      us.push(uEdge);
    }
  }

  us.sort((a, b) => a - b);
  const deduped: number[] = [];
  for (const u of us) {
    if (deduped.length === 0 || u - deduped[deduped.length - 1] > 1e-4) {
      deduped.push(u);
    }
  }

  return deduped.map(evalRow);
}

/**
 * Solve 8x8 linear system (Gaussian elimination with partial pivoting) for the 2D projective homography
 * mapping source rectangle corners -> destination quad corners, returning a CSS matrix3d() string.
 */
function computeQuadMatrix3d(
  srcX0: number,
  srcY0: number,
  srcX1: number,
  srcY1: number,
  dstX0: number,
  dstY0: number,
  dstX1: number,
  dstY1: number,
  dstX2: number,
  dstY2: number,
  dstX3: number,
  dstY3: number,
): string | null {
  const src: Array<[number, number]> = [
    [srcX0, srcY0],
    [srcX1, srcY0],
    [srcX1, srcY1],
    [srcX0, srcY1],
  ];
  const dst: Array<[number, number]> = [
    [dstX0, dstY0],
    [dstX1, dstY1],
    [dstX2, dstY2],
    [dstX3, dstY3],
  ];

  const A: number[][] = [];
  const b: number[] = [];

  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i];
    const [u, v] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
    b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
    b.push(v);
  }

  const n = 8;
  for (let col = 0; col < n; col++) {
    let pivot = col;
    let maxAbs = Math.abs(A[col][col]);
    for (let row = col + 1; row < n; row++) {
      const val = Math.abs(A[row][col]);
      if (val > maxAbs) {
        maxAbs = val;
        pivot = row;
      }
    }
    if (maxAbs < 1e-10) return null;
    if (pivot !== col) {
      const tmpRow = A[col];
      A[col] = A[pivot];
      A[pivot] = tmpRow;
      const tmpB = b[col];
      b[col] = b[pivot];
      b[pivot] = tmpB;
    }

    const diag = A[col][col];
    for (let j = col; j < n; j++) A[col][j] /= diag;
    b[col] /= diag;

    for (let row = 0; row < n; row++) {
      if (row === col) continue;
      const factor = A[row][col];
      if (factor === 0) continue;
      for (let j = col; j < n; j++) A[row][j] -= factor * A[col][j];
      b[row] -= factor * b[col];
    }
  }

  const [h11, h12, h13, h21, h22, h23, h31, h32] = b;
  // Column-major 4x4 CSS matrix3d
  return `matrix3d(${h11.toFixed(6)},${h21.toFixed(6)},0,${h31.toFixed(6)},${h12.toFixed(6)},${h22.toFixed(6)},0,${h32.toFixed(6)},0,0,1,0,${h13.toFixed(6)},${h23.toFixed(6)},0,1)`;
}

/**
 * Play the authentic reverse macOS Genie animation (Restore: progress 1 -> 0 over 500ms linear)
 * emerging from a bottom-center Dock slot into the element's live bounding rect.
 * Returns a cleanup function.
 */
export function runReverseGenieRestore(
  targetEl: HTMLElement,
  durationMs: number = 500,
): () => void {
  if (typeof window === 'undefined') return () => {};
  if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) {
    return () => {};
  }

  const rect = targetEl.getBoundingClientRect();
  if (rect.width < 40 || rect.height < 40) return () => {};

  const win: GenieRect = {
    left: rect.left,
    top: rect.top,
    width: rect.width,
    height: rect.height,
  };

  // Bottom-center Dock slot just below the viewport bottom edge so the window emerges from the Dock
  const slotWidth = 48;
  const slotHeight = 48;
  const slot: GenieRect = {
    left: Math.round((window.innerWidth - slotWidth) / 2),
    top: Math.max(rect.top + rect.height + 16, window.innerHeight - 10),
    width: slotWidth,
    height: slotHeight,
  };

  const overlay = document.createElement('div');
  overlay.className = 'genie-mesh-overlay';
  overlay.setAttribute('aria-hidden', 'true');
  overlay.style.cssText =
    'position:fixed;inset:0;z-index:9999;pointer-events:none;overflow:hidden;';

  // Pre-allocate a pool of 20 clipped DOM clones (peaks around 15-16 strips mid-animation)
  const MAX_STRIPS = 20;
  const strips: HTMLElement[] = [];

  for (let i = 0; i < MAX_STRIPS; i++) {
    const clone = targetEl.cloneNode(true) as HTMLElement;
    clone.removeAttribute('id');
    clone.querySelectorAll('[id]').forEach((el) => el.removeAttribute('id'));
    clone.style.cssText = [
      'position:fixed',
      'left:0',
      'top:0',
      `width:${win.width}px`,
      `height:${win.height}px`,
      'margin:0',
      'transform-origin:0 0',
      'will-change:transform,clip-path',
      'pointer-events:none',
      'display:none',
    ].join(';');
    overlay.appendChild(clone);
    strips.push(clone);
  }

  document.body.appendChild(overlay);

  const prevVisibility = targetEl.style.visibility;
  const prevOpacity = targetEl.style.opacity;
  targetEl.style.visibility = 'hidden';

  let rafId: number | null = null;
  let finished = false;
  const startMs = performance.now();

  const cleanup = () => {
    if (finished) return;
    finished = true;
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    targetEl.style.visibility = prevVisibility;
    targetEl.style.opacity = prevOpacity;
    overlay.remove();
  };

  const frame = (now: number) => {
    if (finished) return;
    const elapsed = now - startMs;
    const t = clamp01(elapsed / durationMs);
    // Reverse Genie (Restore): progress runs linearly from 1 -> 0 over 500ms
    const progress = 1 - t;

    const rows = computeGenieMesh(progress, win, slot);
    const quadCount = Math.min(MAX_STRIPS, Math.max(0, rows.length - 1));

    // Cross-fade last 4% (~20ms) cleanly onto the live window so zero edge jump occurs
    if (progress <= 0.04) {
      const fade = 1 - progress / 0.04;
      targetEl.style.visibility = prevVisibility || 'visible';
      targetEl.style.opacity = String(fade);
      overlay.style.opacity = String(1 - fade);
    } else {
      targetEl.style.visibility = 'hidden';
      overlay.style.opacity = '1';
    }

    for (let i = 0; i < MAX_STRIPS; i++) {
      const el = strips[i];
      if (i >= quadCount) {
        el.style.display = 'none';
        continue;
      }

      const r0 = rows[i];
      const r1 = rows[i + 1];
      const stripH = r1.winY - r0.winY;
      const dstH = r1.screenY - r0.screenY;

      if (stripH < 0.5 || dstH < 0.25) {
        el.style.display = 'none';
        continue;
      }

      const matrix = computeQuadMatrix3d(
        0,
        r0.winY,
        win.width,
        r1.winY,
        r0.screenLeftX,
        r0.screenY,
        r0.screenRightX,
        r0.screenY,
        r1.screenRightX,
        r1.screenY,
        r1.screenLeftX,
        r1.screenY,
      );

      if (!matrix) {
        el.style.display = 'none';
        continue;
      }

      // Pad clip inset by 0.5px so adjacent projective quads have zero hairline seams
      const clipTop = Math.max(0, r0.winY - 0.5);
      const clipBottom = Math.max(0, win.height - r1.winY - 0.5);

      el.style.display = 'block';
      el.style.clipPath = `inset(${clipTop.toFixed(2)}px 0px ${clipBottom.toFixed(2)}px 0px)`;
      el.style.transform = matrix;
    }

    if (t >= 1) {
      cleanup();
      return;
    }

    rafId = requestAnimationFrame(frame);
  };

  rafId = requestAnimationFrame(frame);
  return cleanup;
}
