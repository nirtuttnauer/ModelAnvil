import { ArrowRight } from 'lucide-react';
import { Button } from '../ui';
import { getActiveProjectId } from '../../api/client';
import { firstRunFinished } from '../../api/first-run';
import { t } from '../../i18n';

/** A quiet way into the first-run guide, offered on Overview until that guide reaches a reply or is hidden. */
export function GetStartedCard({ onNavigate }: { onNavigate: (page: string) => void }) {
  if (firstRunFinished(getActiveProjectId())) return null;
  return <p className="get-started-link">
    <Button type="button" variant="quiet" size="sm" onClick={() => onNavigate('Get Started')}>{t('getStarted.link')} <ArrowRight size={14} aria-hidden="true" /></Button>
  </p>;
}
