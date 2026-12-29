import { t, tp } from '../../i18n';
import { shownModel } from '../../api/model-names';
import { useEffect, useState } from 'react';
import { GraduationCap, Radio } from 'lucide-react';
import { Badge, Button, CommandLine, Checkbox, Disclosure, LinkButton, MultilineControl, Notice, Section, Stat, StatRow } from '../ui';
import { errorMessage } from '../../api/client';
import { inferenceBaseUrl, loadConnectModels, type ConnectModel } from '../../api/connect-apps';
import { captureSnippet, clearExchanges, dismissExchange, earlierTurns, hasSystemPrompt, keepExchange, lastQuestion, loadExchanges, loadSettings, saveSettings, toggle, type CaptureSettings, type CapturedExchange } from '../../api/traffic-capture';
import './traffic-capture.css';

/** Turns the replies a strong model gives your real users into training examples for a small one. */
export function TrafficCapture({ token }: { token: string }) {
  const [settings, setSettings] = useState<CaptureSettings | null>(null);
  const [draft, setDraft] = useState<{ enabled: boolean; model_ids: string[] }>({ enabled: false, model_ids: [] });
  const [models, setModels] = useState<ConnectModel[]>([]);
  const [rows, setRows] = useState<CapturedExchange[]>([]);
  const [edits, setEdits] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(''), [error, setError] = useState(''), [notice, setNotice] = useState('');
  const [refresh, setRefresh] = useState(0);

  useEffect(() => {
    const c = new AbortController();
    Promise.all([loadSettings(token, c.signal), loadExchanges(token, c.signal), loadConnectModels(token, c.signal)]).then(([value, page, available]) => {
      if (c.signal.aborted) return;
      setSettings(value); setDraft({ enabled: value.enabled, model_ids: value.model_ids }); setRows(page.results); setModels(available);
    }).catch(e => { if (!c.signal.aborted) setError(errorMessage(e)); });
    return () => c.abort();
  }, [token, refresh]);

  async function run(label: string, work: () => Promise<void>) {
    setBusy(label); setError(''); setNotice('');
    try { await work(); } catch (e) { setError(errorMessage(e)); } finally { setBusy(''); }
  }
  const save = () => run('save', async () => {
    const value = await saveSettings(token, draft); setSettings(value);
    setNotice(value.enabled ? t('traffic.nowOn') : t('traffic.nowOff'));
  });
  const decide = (row: CapturedExchange, keep: boolean) => run(row.exchange_id, async () => {
    if (keep) await keepExchange(token, row.exchange_id, edits[row.exchange_id]); else await dismissExchange(token, row.exchange_id);
    setRows(current => current.filter(r => r.exchange_id !== row.exchange_id));
    setSettings(current => current && { ...current, counts: { ...current.counts, new: Math.max(0, current.counts.new - 1), [keep ? 'kept' : 'dismissed']: current.counts[keep ? 'kept' : 'dismissed'] + 1 } });
  });
  const keepAll = () => run('all', async () => {
    for (const row of rows) await keepExchange(token, row.exchange_id, edits[row.exchange_id]);
    setNotice(tp('traffic.keptAll', rows.length)); setRefresh(n => n + 1);
  });
  const clear = () => run('clear', async () => {
    const { deleted } = await clearExchanges(token); setNotice(tp('traffic.deleted', deleted)); setRefresh(n => n + 1);
  });

  const [headerBefore, headerAfter] = t('traffic.header', { header: '|' }).split('|');
  const baseUrl = inferenceBaseUrl(window.location.origin);
  const changed = settings && (draft.enabled !== settings.enabled || draft.model_ids.join() !== settings.model_ids.join());
  const recordedModel = models.find(m => draft.model_ids.includes(m.id)) ?? models[0];
  const nameOf = (row: CapturedExchange) => { const found = models.find(m => m.id === row.model_ref); return found && !found.deployment ? shownModel(found) : shownModel(row); };
  const kept = settings?.counts.kept ?? 0;

  return <Section title={t('traffic.title')} description={t('traffic.body')}>
    <Disclosure summary={<span className="capture-summary"><Radio size={16} aria-hidden="true" />{settings?.enabled ? <>{t('traffic.recording')}<Badge tone="success">{t('traffic.on')}</Badge></> : t('traffic.setUp')}</span>} variant="card" open={!settings?.enabled || undefined}>
      <Checkbox label={t('traffic.enable')} checked={draft.enabled} onChange={e => setDraft(d => ({ ...d, enabled: e.target.checked }))} disabled={!!busy} />
      <fieldset className="capture-models" disabled={!!busy}>
        <legend>{t('traffic.models')}</legend>
        {models.length ? models.map(m => <Checkbox key={m.id} label={m.deployment ? m.name : shownModel(m)} checked={draft.model_ids.includes(m.id)} onChange={() => setDraft(d => ({ ...d, model_ids: toggle(d.model_ids, m.id) }))} />)
          : <p className="muted">{t('traffic.noModels')}</p>}
        <small className="muted">{headerBefore}<code>X-ModelAnvil-Capture: off</code>{headerAfter}</small>
      </fieldset>
      <div data-ui="actions"><Button type="button" variant="primary" onClick={() => void save()} disabled={!!busy || !changed || (draft.enabled && !draft.model_ids.length)}>{busy === 'save' ? t('traffic.saving') : t('traffic.save')}</Button></div>
      {recordedModel && <div className="capture-connect">
        <p>{t('traffic.point')}</p>
        <CommandLine command={baseUrl} label={t('traffic.baseUrl')} />
        <pre><code>{captureSnippet(baseUrl, recordedModel.id)}</code></pre>
      </div>}
      <p className="muted">{t('traffic.storage', { limit: settings?.limit.toLocaleString('en-US') ?? '2,000' })}</p>
    </Disclosure>
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {notice && <Notice tone="success" role="status">{notice}</Notice>}
    {settings && <StatRow>
      <Stat label={t('traffic.toReview')} value={settings.counts.new} tone={settings.counts.new ? 'caution' : 'neutral'} />
      <Stat label={t('traffic.kept')} value={kept} tone={kept ? 'success' : 'neutral'} hint={kept ? t('traffic.keptHint') : undefined} />
      <Stat label={t('traffic.dismissed')} value={settings.counts.dismissed} />
    </StatRow>}
    {rows.length > 0 && <section className="capture-review" aria-labelledby="capture-review-title">
      <header><h3 id="capture-review-title">{t('traffic.replies')}</h3>
        <div data-ui="actions">
          {kept > 0 && <LinkButton href="#training" size="sm" variant="quiet"><GraduationCap size={16} aria-hidden="true" />{t('traffic.train', { count: kept })}</LinkButton>}
          <Button type="button" size="sm" onClick={() => void keepAll()} disabled={!!busy}>{t('traffic.keepAll', { count: rows.length })}</Button>
          <Button type="button" size="sm" variant="quiet" onClick={() => void clear()} disabled={!!busy}>{t('traffic.deleteAll')}</Button>
        </div></header>
      <ol className="capture-list">{rows.map(row => {
        const editing = row.exchange_id in edits;
        return <li key={row.exchange_id} className="capture-item">
          <div className="capture-meta"><Badge tone="info">{nameOf(row) || t('traffic.model')}</Badge>
            {hasSystemPrompt(row.messages) && <small className="muted">{t('traffic.withSystem')}</small>}
            {row.elapsed_seconds != null && <small className="muted">{row.elapsed_seconds.toFixed(1)} s</small>}
            <small className="muted">{new Date(row.created_at).toLocaleString()}</small></div>
          {earlierTurns(row.messages).length > 0 && <Disclosure summary={tp('traffic.earlier', earlierTurns(row.messages).length)} variant="quiet">
            <div className="capture-turns">{earlierTurns(row.messages).map((m, i) => <p key={i} data-role={m.role}><strong>{m.role === 'user' ? t('traffic.user') : t('chat.assistant')}</strong>{m.content}</p>)}</div>
          </Disclosure>}
          <p className="capture-question"><strong>{t('traffic.user')}</strong>{lastQuestion(row.messages)}</p>
          {editing ? <MultilineControl label={t('traffic.replyToTrain')} rows={3} value={edits[row.exchange_id]} onChange={e => setEdits(v => ({ ...v, [row.exchange_id]: e.target.value }))} disabled={!!busy} />
            : <p className="capture-reply"><strong>{t('traffic.reply')}</strong>{row.reply}</p>}
          <div data-ui="actions">
            <Button type="button" size="sm" variant="primary" onClick={() => void decide(row, true)} disabled={!!busy || (editing && !edits[row.exchange_id].trim())}>{editing ? t('traffic.keepEdited') : t('traffic.keep')}</Button>
            {!editing && <Button type="button" size="sm" onClick={() => setEdits(v => ({ ...v, [row.exchange_id]: row.reply }))} disabled={!!busy}>{t('traffic.edit')}</Button>}
            <Button type="button" size="sm" variant="quiet" onClick={() => void decide(row, false)} disabled={!!busy}>{t('traffic.dismiss')}</Button>
          </div>
        </li>;
      })}</ol>
    </section>}
    {settings?.enabled && !rows.length && <p className="muted">{t('traffic.empty')}</p>}
  </Section>;
}
