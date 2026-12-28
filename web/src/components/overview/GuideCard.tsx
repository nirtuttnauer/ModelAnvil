import { ArrowRight, Sparkles } from 'lucide-react';
import { Button, Card, JourneySteps, LinkButton } from '../ui';
import { GUIDE_STEPS, stepIndex } from '../../api/first-run';
import { useGuide } from './useGuide';
import { t } from '../../i18n';

/** Home's one main action while nothing was built yet: the step the guide on Get Started is at. */
export function GuideCard({ token, refreshKey, onDismiss }: { token: string; refreshKey: number; onDismiss(): void }) {
  const { step, state, loading } = useGuide(token, refreshKey);
  const at = state === 'no_runtime' || state === 'no_model' ? state : 'no_build';
  return <Card tone="accent" padded className="guide-card" aria-labelledby="guide-card-title" aria-busy={loading}>
    <p className="first-run-eyebrow"><Sparkles size={14} aria-hidden="true" /> {t('start.title')}</p>
    <h2 id="guide-card-title">{loading ? t('start.checking') : t(`start.home.${at}.title`)}</h2>
    <p>{loading ? t('start.lead') : t(`start.home.${at}.description`)}</p>
    {!loading && <JourneySteps steps={GUIDE_STEPS.map(name => t(`start.step.${name}`))} current={stepIndex(step)} label={t('start.steps')} />}
    <div data-ui="actions">
      <LinkButton variant="primary" href="#get-started">{t(loading ? 'start.home.open' : `start.home.${at}.label`)} <ArrowRight size={16} aria-hidden="true" /></LinkButton>
      <Button type="button" variant="quiet" onClick={onDismiss}>{t('start.skip')}</Button>
    </div>
  </Card>;
}
