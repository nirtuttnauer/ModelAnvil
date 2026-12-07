import { Database, ListChecks, Cpu, type LucideIcon } from 'lucide-react';
import { t, type MessageKey } from '../../i18n';

const steps: { key: string; icon: LucideIcon }[] = [
  { key: 'model', icon: Cpu },
  { key: 'examples', icon: Database },
  { key: 'plan', icon: ListChecks },
];

/** Side guide for the three-step fine-tune flow; the current step is highlighted. */
export function GuidedTrainingAside({ current }: { current: number }) {
  return <aside className="training-guide" aria-label={t('train.guide.title')}>
    <h2>{t('train.guide.title')}</h2>
    <ol>
      {steps.map(({ key, icon: Icon }, index) => <li key={key} className={index === current ? 'training-guide-current' : index < current ? 'training-guide-done' : undefined} aria-current={index === current ? 'step' : undefined}>
        <span className="training-guide-icon" aria-hidden="true"><Icon size={16} /></span>
        <div><strong>{t(`train.guide.${key}` as MessageKey)}</strong><p>{t(`train.guide.${key}Body` as MessageKey)}</p></div>
      </li>)}
    </ol>
  </aside>;
}
