import { ArrowRight, Sparkles } from 'lucide-react';
import { Button, Card } from '../ui';
import { getActiveProjectId } from '../../api/client';
import { firstRunFinished, firstRunKey, firstRunProgress, readFirstRun } from '../../api/first-run';
import { t } from '../../i18n';

/** Offered on Overview until the first-run guide reaches a reply or is hidden. */
export function GetStartedCard({ onNavigate }: { onNavigate: (page: string) => void }) {
  const project = getActiveProjectId();
  if (firstRunFinished(project)) return null;
  const record = readFirstRun(localStorage.getItem(firstRunKey(project)), Date.now());
  const progress = firstRunProgress({ computerReady: Boolean(record.computerAt), hasModel: Boolean(record.modelAt),
    replied: Boolean(record.replyAt), tuned: Boolean(record.fineTuneAt) });
  return <Card padded tone="accent" className="get-started-card" aria-labelledby="get-started-card-title">
    <Sparkles size={20} aria-hidden="true" className="get-started-card-icon" />
    <div><h2 id="get-started-card-title">{t('getStarted.title')}</h2>
      <p>{t('getStarted.body')}</p>
      <div className="get-started-progress"><progress value={progress.completed} max={progress.total} aria-label={t('start.steps')} /><span aria-hidden="true">{progress.completed}/{progress.total}</span></div></div>
    <Button type="button" variant="primary" onClick={() => onNavigate('Get Started')}>{t('nav.get-started')} <ArrowRight size={16} aria-hidden="true" /></Button>
  </Card>;
}
