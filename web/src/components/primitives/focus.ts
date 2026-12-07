import { useEffect, type RefObject } from 'react';

const FOCUSABLE = 'button:not(:disabled), [href], input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [tabindex]:not([tabindex="-1"])';

/**
 * Focus handling for drawers and popovers that are not modal dialogs:
 * move focus into the panel when it opens and give it back to the opener when it
 * closes, unless the user has already moved focus somewhere else.
 */
export function useFocusReturn(open: boolean, panel: RefObject<HTMLElement | null>) {
  useEffect(() => {
    if (!open) return;
    const opener = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const frame = requestAnimationFrame(() => {
      const element = panel.current;
      if (element && !element.contains(document.activeElement)) element.querySelector<HTMLElement>(FOCUSABLE)?.focus();
    });
    return () => {
      cancelAnimationFrame(frame);
      const active = document.activeElement;
      const lost = !active || active === document.body || !!panel.current?.contains(active);
      if (opener?.isConnected && lost) opener.focus();
    };
  }, [open, panel]);
}
