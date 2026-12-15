import { ArrowRight } from 'lucide-react';
import { t } from '../../i18n';

export interface JourneyStep { page: string; label: string; href: string }

/**
 * Where this page sits in the model journey (model → data → fine-tune → evaluate → release),
 * as one compact line: the step number and name, plus a link to the next step.
 * The rail already lists every step, so this keeps the orientation hint without repeating it,
 * and it renders only when the current page is one of the journey steps.
 */
export function JourneyNav({ steps, active, onNavigate }: { steps: JourneyStep[]; active: string; onNavigate(page: string): void }) {
  const current = steps.findIndex(step => step.page === active);
  if (current < 0) return null;
  const next = steps[current + 1];
  const open = (page: string) => (event: React.MouseEvent) => { if (event.metaKey || event.ctrlKey || event.shiftKey || event.button !== 0) return; event.preventDefault(); onNavigate(page); };
  return <nav className="journey-nav" aria-label={t('journey.label')}>
    <p data-ui="kicker" className="journey-nav-progress" style={{ margin: 0 }}>
      <span aria-hidden="true">{current + 1}/{steps.length}</span> {steps[current].label}
    </p>
    {next && <a className="journey-nav-next" href={next.href} onClick={open(next.page)}>{t('journey.next', { step: next.label })}<ArrowRight size={14} aria-hidden="true" /></a>}
  </nav>;
}
