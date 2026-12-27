import { useEffect, useRef, useState, type ComponentPropsWithRef } from 'react';
import { Check, Copy } from 'lucide-react';
import { t } from '../../i18n';
import { announce } from './announce';

/**
 * A command to run or a value to paste. It stays on one line (scrolling sideways when it is longer than the space),
 * so it never breaks mid-word, and it always has a copy button beside it.
 */
export function CommandLine({ command, label, ...props }: ComponentPropsWithRef<'div'> & { command: string; label?: string }) {
  const [copied, setCopied] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => () => { if (timer.current) clearTimeout(timer.current); }, []);
  async function copy() {
    try {
      await navigator.clipboard.writeText(command);
      setCopied(true); announce(t('start.copied'));
      if (timer.current) clearTimeout(timer.current);
      timer.current = setTimeout(() => setCopied(false), 2000);
    } catch { /* the command stays selectable */ }
  }
  return <div data-ui="command" {...props}>
    <code tabIndex={0} aria-label={label}>{command}</code>
    <button type="button" data-ui="command-copy" onClick={() => void copy()} aria-label={label ? `${t('start.copy')}: ${label}` : t('start.copy')}>
      {copied ? <Check size={14} aria-hidden="true" /> : <Copy size={14} aria-hidden="true" />}<span>{copied ? t('start.copied') : t('start.copy')}</span>
    </button>
  </div>;
}
