import { ArrowRight } from 'lucide-react';
import { t } from '../../i18n';

export interface JourneyStep { page: string; label: string; href: string }

/**
 * The model journey (model → data → fine-tune → evaluate → release) as links under the page title.
 * It shows where this page sits and offers the next step, so the main flow never depends on the rail.
 */
export function JourneyNav({ steps, active, onNavigate }: { steps: JourneyStep[]; active: string; onNavigate(page: string): void }) {
  const current = steps.findIndex(step => step.page === active);
  if (current < 0) return null;
  const next = steps[current + 1];
  const open = (page: string) => (event: React.MouseEvent) => { if (event.metaKey || event.ctrlKey || event.shiftKey || event.button !== 0) return; event.preventDefault(); onNavigate(page); };
  return <nav className="journey-nav" aria-label={t('journey.label')}>
    <ol>
      {steps.map((step, index) => <li key={step.page} data-state={index < current ? 'before' : index === current ? 'current' : 'after'}>
        <a href={step.href} aria-current={index === current ? 'page' : undefined} onClick={open(step.page)}><span aria-hidden="true">{index + 1}</span>{step.label}</a>
      </li>)}
    </ol>
    {next && <a className="journey-nav-next" href={next.href} onClick={open(next.page)}>{t('journey.next', { step: next.label })}<ArrowRight size={14} aria-hidden="true" /></a>}
  </nav>;
}
