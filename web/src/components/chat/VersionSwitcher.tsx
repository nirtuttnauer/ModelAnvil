import { ChevronLeft, ChevronRight } from 'lucide-react';
import { Button } from '../ui';

/** "‹ 2 / 3 ›" control for flipping between edited or regenerated versions. */
export function VersionSwitcher({ position, count, disabled, label, onChange }: { position: number; count: number; disabled?: boolean; label: string; onChange(position: number): void }) {
  return <span className="chat-version-switcher" role="group" aria-label={`${label} versions`}>
    <Button type="button" variant="quiet" icon size="sm" aria-label={`Previous ${label} version`} disabled={disabled || position <= 0} onClick={() => onChange(position - 1)}><ChevronLeft size={14} aria-hidden="true" /></Button>
    <span aria-live="polite">{position + 1} / {count}</span>
    <Button type="button" variant="quiet" icon size="sm" aria-label={`Next ${label} version`} disabled={disabled || position >= count - 1} onClick={() => onChange(position + 1)}><ChevronRight size={14} aria-hidden="true" /></Button>
  </span>;
}
