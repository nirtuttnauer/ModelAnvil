import { useState } from 'react';
import { MessageSquare } from 'lucide-react';
import { Button, LinkButton, Notice, Section, When } from '../ui';
import { errorMessage } from '../../api/client';
import { joinBuiltModel, modelHash, type BuiltModelDetail, type BuiltVersion } from '../../api/built-models';
import { isActive } from '../../api/model-builds';
import { handoffHash } from '../../api/resource-routes';
import { t } from '../../i18n';
import { useReviewOnly } from '../access/Access';

/** What apps get when they call this model, in one sentence, and what a newer version means for them. */
export function CurrentModel({ model, shown }: { model: BuiltModelDetail; shown: BuiltVersion }) {
  const reviewOnly = useReviewOnly();
  const { live, current, latest } = model, liveVersion = live?.version ?? null;
  const sentence = live ? liveVersion ? t('built.current.live', { version: liveVersion, name: live.name }) : t('built.current.other', { name: live.name, model: live.model_name })
    : current ? t('built.current.ready', { version: current.version }) : t(latest && isActive(latest.status) ? 'built.current.first' : 'built.current.none');
  const newer = liveVersion && latest && latest.version > liveVersion && (latest.status === 'failed' ? 'failed' : isActive(latest.status) ? 'active' : null);
  // The open version when it can answer, else the one apps get.
  const answering = shown.status === 'completed' && shown.model_version_id ? shown : current?.model_version_id ? current : null;
  // A version that needs a person, or one proven better that is not live yet, has its own main action below.
  const elsewhere = shown.status === 'waiting' || shown.status === 'failed' || (shown.evaluation?.outcome === 'better' && !shown.live && !live);
  return <Section title={t('built.current')} variant="card">
    <p className="model-current">{sentence} {live?.since && <span className="muted">{(() => { const [before, after] = t('built.current.since', { when: '\u0000' }).split('\u0000'); return <>{before}<When value={live.since} />{after}</>; })()}</span>}</p>
    {newer && <Notice tone={newer === 'failed' ? 'caution' : 'info'} as="p">{t(`built.newer.${newer}`, { version: latest!.version, live: liveVersion! })}
      {latest!.version !== shown.version && <> <a href={modelHash(model.model_id, latest!.version)}>{t('built.open', { version: latest!.version })}</a></>}</Notice>}
    {answering && !reviewOnly && <div data-ui="actions"><LinkButton variant={elsewhere ? 'secondary' : 'primary'} href={handoffHash('chat', 'model-version', answering.model_version_id!)}>
      <MessageSquare size={16} aria-hidden="true" />{t('built.try', { version: answering.version })}</LinkButton></div>}
  </Section>;
}

/** Two models with one name are never put together by themselves. This offers it, and says what it does before it happens. */
export function SameName({ model, token, onJoined }: { model: BuiltModelDetail; token: string; onJoined(model: BuiltModelDetail): void }) {
  const reviewOnly = useReviewOnly();
  const [asking, setAsking] = useState(false), [busy, setBusy] = useState(false), [error, setError] = useState('');
  const [other] = model.same_name;
  if (!other || reviewOnly) return null;
  async function join() {
    setBusy(true); setError('');
    try { onJoined(await joinBuiltModel(token, model.model_id, other.model_id)); setAsking(false); } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  const [before, after] = t('built.same.body', { name: other.name, when: '\u0000' }).split('\u0000');
  return <Section title={t('built.same.title')} level={2}>
    <p className="model-current" dir="auto">{before}<When value={other.created_at} />{after}</p>
    {asking && <Notice tone="caution" as="p">{t('built.same.confirm')}</Notice>}
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    <div data-ui="actions">
      <Button type="button" disabled={busy} onClick={() => asking ? void join() : setAsking(true)}>{t('built.same.join')}</Button>
      {asking ? <Button type="button" variant="quiet" disabled={busy} onClick={() => setAsking(false)}>{t('common.cancel')}</Button> : <a href={modelHash(other.model_id)}>{t('built.same.open')}</a>}
    </div>
  </Section>;
}
