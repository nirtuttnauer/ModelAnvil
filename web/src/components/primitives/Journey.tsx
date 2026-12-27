import type { ComponentPropsWithRef } from 'react';
import { t } from '../../i18n';

/**
 * Numbered journey steps; the current step is highlighted and earlier steps marked done.
 * `compact` is for steps inside one page (a wizard): one line, "Step 2 of 3: Add examples", over a segmented bar,
 * so it never competes with the page's journey bar.
 */
export function JourneySteps({ steps, current, compact, label = 'Steps', ...props }: ComponentPropsWithRef<'ol'> & { steps: readonly string[]; current: number; compact?: boolean; label?: string }) {
  if (compact) {
    const index = Math.min(Math.max(current, 0), steps.length - 1);
    return <div data-ui="step-progress">
      <p aria-hidden="true"><span>{t('journey.stepOf', { current: index + 1, total: steps.length })}</span> <strong>{steps[index]}</strong></p>
      <ol aria-label={label} {...props}>
        {steps.map((step, i) => <li key={step} aria-current={i === index ? 'step' : undefined} data-done={i < index || undefined}><span className="sr-only">{step}</span></li>)}
      </ol>
    </div>;
  }
  return <ol data-ui="journey" aria-label={label} {...props}>
    {steps.map((step, index) => <li key={step} aria-current={index === current ? 'step' : undefined} data-done={index < current || undefined}><span>{step}</span></li>)}
  </ol>;
}
