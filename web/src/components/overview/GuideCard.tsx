import { ArrowRight, Sparkles } from 'lucide-react';
import { Button, Card, JourneySteps, LinkButton } from '../ui';
import { GUIDE_STEPS, stepIndex } from '../../api/first-run';
import { HeroWaiting } from './HeroWaiting';
import { useGuide } from './useGuide';
import { t } from '../../i18n';

/** The computer and the model are set up on Get started, so Home only looks now and then whether that is done. */
const SETUP_MS = 15_000;

/** Home's one main action while nothing was built yet: the step the guide on Get Started is at. */
export function GuideCard({ token, onDismiss }: { token: string; onDismiss(): void }) {
  const { step, state, loading, errors } = useGuide(token, { setupMs: SETUP_MS });
  const at = state === 'no_runtime' || state === 'no_model' ? state : 'no_build';
  if (loading && !errors.builds) return <HeroWaiting />;
  return <Card tone="accent" padded className="guide-card" aria-labelledby="guide-card-title">
    <p className="first-run-eyebrow"><Sparkles size={14} aria-hidden="true" /> {t('start.title')}</p>
    <h2 id="guide-card-title">{t(`start.home.${at}.title`)}</h2>
    <p>{t(`start.home.${at}.description`)}</p>
    <JourneySteps steps={GUIDE_STEPS.map(name => t(`start.step.${name}`))} current={stepIndex(step)} label={t('start.steps')} />
    <div data-ui="actions">
      <LinkButton variant="primary" href="#get-started">{t(`start.home.${at}.label`)} <ArrowRight size={16} aria-hidden="true" /></LinkButton>
      <Button type="button" variant="quiet" onClick={onDismiss}>{t('start.skip')}</Button>
    </div>
  </Card>;
}
