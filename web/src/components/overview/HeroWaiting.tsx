import { Sparkles } from 'lucide-react';
import { Card } from '../ui';
import { t } from '../../i18n';

/** Holds the place of Home's main card until it is known which one leads, so no card is shown and then swapped for another. */
export function HeroWaiting() {
  return <Card tone="accent" padded className="guide-card hero-waiting" aria-labelledby="hero-waiting-title" aria-busy>
    <h2 id="hero-waiting-title"><Sparkles size={18} aria-hidden="true" /> {t('overview.findingNext')}</h2>
    <p>{t('overview.checkingRecords')}</p>
  </Card>;
}
