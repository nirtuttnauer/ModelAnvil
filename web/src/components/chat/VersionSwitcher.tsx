import { t } from '../../i18n';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import { Button } from '../ui';

/** "‹ 2 / 3 ›" control for flipping between edited or regenerated versions. */
export function VersionSwitcher({ position, count, disabled, of, onChange }: { position: number; count: number; disabled?: boolean; of: 'message' | 'response'; onChange(position: number): void }) {
  return <span className="chat-version-switcher" role="group" aria-label={t(`play.version.${of}`)}>
    <Button type="button" variant="quiet" icon size="sm" aria-label={t(`play.version.${of}.previous`)} disabled={disabled || position <= 0} onClick={() => onChange(position - 1)}><ChevronLeft size={14} aria-hidden="true" /></Button>
    <span aria-live="polite">{position + 1} / {count}</span>
    <Button type="button" variant="quiet" icon size="sm" aria-label={t(`play.version.${of}.next`)} disabled={disabled || position >= count - 1} onClick={() => onChange(position + 1)}><ChevronRight size={14} aria-hidden="true" /></Button>
  </span>;
}
