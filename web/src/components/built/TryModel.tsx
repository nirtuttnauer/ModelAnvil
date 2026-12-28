import { useEffect, useRef, useState, type FormEvent } from 'react';
import { Badge, Button, LinkButton, MultilineControl, Notice } from '../ui';
import { errorMessage } from '../../api/client';
import { askOnce } from '../../api/inference';
import { handoffHash } from '../../api/resource-routes';
import type { BuiltModelDetail, BuiltVersion } from '../../api/built-models';
import { t } from '../../i18n';

/** What a model answered: for a model that sorts, the one label it chose. */
type Answer = { text: string; label: string | null; version: number | null };

/**
 * One message in, one answer out, asked the way the blind test asked. A live version is asked by the name apps call, so the
 * answer here is the answer an app gets; any other version is asked directly.
 */
export function TryModel({ model, version, token, primary, onAsked }: { model: BuiltModelDetail; version: BuiltVersion; token: string; primary: boolean; onAsked(message: string): void }) {
  const request = version.request!, sorts = model.labels.length > 0 && model.task === 'classification';
  const [text, setText] = useState(''), [answer, setAnswer] = useState<Answer | null>(null);
  const [busy, setBusy] = useState(false), [error, setError] = useState('');
  const asking = useRef<AbortController | null>(null);
  useEffect(() => () => asking.current?.abort(), []);
  async function ask(event: FormEvent) {
    event.preventDefault();
    const asked = text.trim();
    if (!asked || busy) return;
    const controller = asking.current = new AbortController();
    setBusy(true); setError(''); setAnswer(null);
    try {
      const { text: reply, servedBy } = await askOnce(token, { model: version.live && model.live ? model.live.name : version.model_version_id!, message: asked,
        max_tokens: request.max_tokens, temperature: request.temperature }, controller.signal);
      onAsked(asked);
      setAnswer({ text: reply.trim(), label: model.labels.find(label => label.toLowerCase() === reply.trim().toLowerCase()) ?? null,
        version: model.versions.find(item => item.model_version_id === servedBy)?.version ?? null });
    } catch (e) { if (!controller.signal.aborted) setError(errorMessage(e)); } finally { if (!controller.signal.aborted) setBusy(false); }
  }
  return <form className="model-try" onSubmit={event => void ask(event)}>
    <MultilineControl label={t('use.try.label', { version: version.version })} rows={2} dir="auto" value={text} maxLength={4000} disabled={busy}
      onChange={event => setText(event.target.value)} />
    <div data-ui="actions">
      <Button type="submit" variant={primary ? 'primary' : 'secondary'} disabled={busy || !text.trim()}>{t(busy ? 'use.try.busy' : 'use.try.ask')}</Button>
      <LinkButton variant="quiet" href={handoffHash('chat', 'model-version', version.model_version_id!)}>{t('use.try.chat')}</LinkButton>
    </div>
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    <div role="status">{answer && <div className="model-answer">
      {sorts && answer.label ? <strong className="model-answer-label" dir="auto">{answer.label}</strong> : <p className="model-answer-text" dir="auto">{answer.text || t('use.try.empty')}</p>}
      {sorts && !answer.label && <Badge tone="caution">{t('use.try.notLabel')}</Badge>}
      {answer.version && <small className="muted">{t('use.try.by', { version: answer.version })}</small>}
    </div>}</div>
  </form>;
}
