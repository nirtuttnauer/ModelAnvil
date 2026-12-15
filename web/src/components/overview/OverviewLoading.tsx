import { useEffect, useState, type ReactNode } from 'react';

/**
 * True only after `busy` has stayed true for `delay` ms. Bounds an otherwise indefinite
 * spinner: the caller can show a "server is slow" message with a retry action instead.
 * A changing `resetKey` (a retry counter) restarts the wait.
 */
export function useSlowLoading(busy: boolean, delay = 4000, resetKey?: unknown): boolean {
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    setSlow(false);
    if (!busy) return;
    const timer = window.setTimeout(() => setSlow(true), delay);
    return () => window.clearTimeout(timer);
  }, [busy, delay, resetKey]);
  return slow;
}

/** A shimmering line that keeps the height of the text it stands in for. */
export function SkeletonLine({ width = '100%', height = 10, round }: { width?: string | number; height?: number; round?: boolean }) {
  return <span className="overview-skeleton-line" aria-hidden="true" style={{ width, height, borderRadius: round ? '50%' : undefined }} />;
}

/** One status line for assistive tech; stable skeletons for everyone else. */
export function LoadingBlock({ label, className, children }: { label: string; className?: string; children: ReactNode }) {
  return <div className={className} data-ui="overview-loading" role="status" aria-live="polite">
    <span className="overview-sr-only">{label}</span>
    <div aria-hidden="true">{children}</div>
  </div>;
}

const ROW_WIDTHS = ['64%', '82%', '48%'];

/** Rows the height of an active-work/results row, so the card does not jump when data lands. */
export function WorkRowsSkeleton({ rows = 3 }: { rows?: number }) {
  return <ul className="work-rows overview-skeleton-rows" aria-hidden="true">
    {Array.from({ length: rows }, (_, index) => <li key={index}>
      <span><SkeletonLine width={ROW_WIDTHS[index % ROW_WIDTHS.length]} height={14} /><SkeletonLine width={72} height={22} /></span>
      <SkeletonLine width={56} height={12} />
    </li>)}
  </ul>;
}
