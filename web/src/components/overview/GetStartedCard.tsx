import { ArrowRight, Sparkles } from 'lucide-react';
import { Button, Card } from '../ui';
import { getActiveProjectId } from '../../api/client';
import { firstRunFinished } from '../../api/first-run';

/** Offered on Overview until the first-run guide reaches a reply or is hidden. */
export function GetStartedCard({ onNavigate }: { onNavigate: (page: string) => void }) {
  if (firstRunFinished(getActiveProjectId())) return null;
  return <Card padded tone="accent" className="get-started-card" aria-labelledby="get-started-card-title">
    <Sparkles size={20} aria-hidden="true" className="get-started-card-icon" />
    <div><h2 id="get-started-card-title">New here? Get your first reply in a few minutes.</h2>
      <p>We check your computer, set up a model that fits it, and open a chat with it.</p></div>
    <Button type="button" variant="primary" onClick={() => onNavigate('Get Started')}>Get started <ArrowRight size={16} aria-hidden="true" /></Button>
  </Card>;
}
