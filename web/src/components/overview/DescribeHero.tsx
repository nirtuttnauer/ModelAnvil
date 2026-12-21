import { useState } from 'react';
import { Sparkles, Wand2 } from 'lucide-react';
import { Button, Card, MultilineControl } from '../ui';
import { DESCRIPTION_EXAMPLES, describeHash } from '../../api/model-spec';
import { t, type MessageKey } from '../../i18n';
import '../models/describe-model.css';

/** The Overview hero for a new workspace: one sentence about the job, then one button to the drafted plan. */
export function DescribeHero() {
  const [text, setText] = useState('');
  const draft = (value: string) => { window.location.hash = describeHash(value); };
  return <Card tone="accent" padded className="describe-model describe-hero" aria-labelledby="describe-hero-title">
    <header className="describe-head">
      <span className="describe-icon" aria-hidden="true"><Wand2 size={18} /></span>
      <div>
        <h2 id="describe-hero-title">{t('describe.title')}</h2>
        <p className="muted">{t('describe.heroLede')}</p>
      </div>
    </header>
    <form className="describe-form" onSubmit={event => { event.preventDefault(); draft(text); }}>
      <MultilineControl label={t('describe.label')} hint={t('describe.hint')} value={text} rows={2} maxLength={2000} dir="auto"
        onChange={event => setText(event.target.value)} />
      <div className="describe-examples" role="group" aria-label={t('describe.try')}>
        <span className="muted">{t('describe.try')}</span>
        {DESCRIPTION_EXAMPLES.map(key => <button key={key} type="button" className="describe-chip"
          onClick={() => draft(t(`describe.example.${key}` as MessageKey))}>{t(`describe.exampleName.${key}` as MessageKey)}</button>)}
      </div>
      <div data-ui="actions"><Button type="submit" variant="primary" disabled={text.trim().length < 12}><Sparkles size={16} aria-hidden="true" />{t('describe.heroCta')}</Button></div>
    </form>
  </Card>;
}
