import { useCallback, useEffect, useState } from 'react';
import { ApiRequestError, errorMessage } from '../../api/client';
import { cleanupProblem } from '../../api/cleanup';
import { inDays, lastClean, losses, readKept, readRemoved, saveLimits, validDays, type Kept, type KeptKind } from '../../api/kept';
import { getLocale, t, type MessageKey } from '../../i18n';
import { Button, Checkbox, Notice, RecordTable, Section, TextControl } from '../ui';
import './kept-data.css';

const COUNT_MS = 300;
const DEFAULT_UNUSED = '90';
const FIXED: Record<string, number> = { week: 7, days: 2 };
const moment = (at: string) => new Date(at).toLocaleString(getLocale(), { dateStyle: 'medium', timeStyle: 'short' });
const nameOf = (kind: string) => t(`kept.kind.${kind}` as MessageKey);

function stays(row: KeptKind, kept: Kept): string {
  if (row.stays === 'period') return inDays(kept.period_days);
  if (row.stays in FIXED) return inDays(FIXED[row.stays]);
  if (row.stays === 'unused' && kept.unused_build_days) return t('kept.stays.unused', { days: inDays(kept.unused_build_days) });
  if (row.stays === 'kept' || row.stays === 'unused') return t(row.delete ? 'kept.stays.kept' : 'kept.stays.project');
  return t(`kept.stays.${row.stays}` as MessageKey);
}

function Cleaned({ row }: { row: KeptKind }) {
  const { state, at } = lastClean(row.runs);
  const time = at ? moment(at) : '';
  if (state === 'ok') return <>{time}</>;
  return <span data-tone={state === 'failed' ? 'error' : state === 'late' ? 'caution' : undefined} className={state === 'none' || state === 'waiting' ? 'muted' : 'kept-problem'}>
    {t(state === 'late' && !time ? 'kept.clean.waiting' : `kept.clean.${state}`, { time })}</span>;
}

/** Everything that is stored: where, how long, how many and when it was last cleaned, with the limits a person can change. */
export function KeptData({ token }: { token: string }) {
  const [kept, setKept] = useState<Kept | null>(null);
  const [period, setPeriod] = useState('');
  const [limited, setLimited] = useState(false);
  const [unused, setUnused] = useState(DEFAULT_UNUSED);
  const [removed, setRemoved] = useState<Record<string, number> | null>(null);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [busy, setBusy] = useState(false);

  const show = useCallback((value: Kept) => {
    setKept(value); setPeriod(String(value.period_days)); setLimited(value.unused_build_days !== null);
    if (value.unused_build_days !== null) setUnused(String(value.unused_build_days));
    setRemoved(null);
  }, []);
  useEffect(() => {
    const controller = new AbortController();
    readKept(token, controller.signal).then(value => { if (!controller.signal.aborted) show(value); })
      .catch(e => { if (!controller.signal.aborted) setError(errorMessage(e)); });
    return () => controller.abort();
  }, [token, show]);

  const days = kept ? validDays(period, kept.period_range) : null;
  const idle = kept && limited ? validDays(unused, kept.unused_range) : null;
  const shorter = !!kept && days !== null && days < kept.period_days ? days : undefined;
  const newIdle = !!kept && idle !== null && idle !== kept.unused_build_days ? idle : undefined;
  const asks = shorter !== undefined || newIdle !== undefined;
  const changes = !!kept && ((days !== null && days !== kept.period_days) || (limited ? newIdle !== undefined : kept.unused_build_days !== null));
  // What a shorter limit deletes is counted while the person types, so it is there before they can save.
  useEffect(() => {
    setRemoved(null);
    if (!asks) return;
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      readRemoved(token, { period_days: shorter, unused_build_days: newIdle }, controller.signal)
        .then(value => { if (!controller.signal.aborted) { setRemoved(value); setError(''); } })
        .catch(e => { if (!controller.signal.aborted) setError(errorMessage(e)); });
    }, COUNT_MS);
    return () => { window.clearTimeout(timer); controller.abort(); };
  }, [token, asks, shorter, newIdle]);

  async function save(event: React.FormEvent) {
    event.preventDefault();
    if (!kept) return;
    setBusy(true); setError(''); setNotice('');
    try {
      show(await saveLimits(token, {
        ...(days !== null && days !== kept.period_days ? { period_days: days } : {}),
        ...(limited ? (newIdle !== undefined ? { unused_build_days: newIdle } : {}) : kept.unused_build_days !== null ? { unused_build_days: null } : {}),
        ...(shorter !== undefined ? { agreed: losses(removed ?? {}).total } : {}),
      }));
      setNotice(t('kept.saved'));
    } catch (e) {
      if (e instanceof ApiRequestError && e.status === 409) {
        setNotice(t('kept.changed'));
        await readRemoved(token, { period_days: shorter, unused_build_days: newIdle }).then(setRemoved).catch(failed => setError(errorMessage(failed)));
      } else setError(errorMessage(e));
    } finally { setBusy(false); }
  }

  if (!kept) return error ? <Notice as="p" tone="error" role="alert">{error}</Notice> : null;
  const lost = losses(removed ?? {});
  const problem = cleanupProblem(kept.kinds.flatMap(row => row.runs));
  const range = ([from, to]: [number, number]) => t('kept.range', { from, to: inDays(to) });
  return <div className="kept-data">
    <Section level={3} title={t('kept.title')} description={t('cleanup.schedule')}>
      {problem && <Notice as="p" tone={problem.tone} role={problem.tone === 'error' ? 'alert' : 'status'}>{t(problem.key, {
        kinds: problem.kinds.map(kind => t(`cleanup.kind.${kind}` as MessageKey)).join(', '), time: problem.at ? moment(problem.at) : t('kept.clean.waiting') })}</Notice>}
      <div className="table-scroll"><RecordTable aria-label={t('kept.title')} density="compact">
        <thead><tr><th scope="col">{t('kept.column.kind')}</th><th scope="col">{t('kept.column.stays')}</th><th scope="col">{t('kept.column.count')}</th><th scope="col">{t('kept.column.cleaned')}</th></tr></thead>
        <tbody>{kept.kinds.map(row => <tr key={row.kind}>
          <td><strong>{nameOf(row.kind)}</strong><small>{t(`kept.where.${row.where}`)}{row.delete && <> · <a href={`#${row.delete}`} aria-label={t('kept.deleteOf', { kind: nameOf(row.kind) })}>{t('kept.delete')}</a></>}</small></td>
          <td>{stays(row, kept)}</td>
          <td>{row.count === null ? <span className="muted">{t('kept.hidden')}</span> : <span className="kept-number">{row.count.toLocaleString(getLocale())}</span>}</td>
          <td><Cleaned row={row} /></td>
        </tr>)}</tbody>
      </RecordTable></div>
    </Section>
    <Section level={3} title={t('kept.limits')}>
      {error && <Notice as="p" tone="error" role="alert">{error}</Notice>}
      {!kept.may_change ? <p className="muted">{t('kept.onlyAdmins')}</p> : <form onSubmit={e => void save(e)}><fieldset disabled={busy}>
        <TextControl label={t('kept.period')} hint={range(kept.period_range)} type="number" required min={kept.period_range[0]} max={kept.period_range[1]} value={period}
          onChange={e => { setPeriod(e.target.value); setNotice(''); }} />
        <Checkbox label={t('kept.unused')} hint={t('kept.unusedLead')} checked={limited} onChange={e => { setLimited(e.target.checked); setNotice(''); }} />
        {limited && <TextControl label={t('kept.unusedDays')} hint={range(kept.unused_range)} type="number" required min={kept.unused_range[0]} max={kept.unused_range[1]} value={unused}
          onChange={e => { setUnused(e.target.value); setNotice(''); }} />}
        <div role="status" className="kept-status">
          {notice && <Notice as="p">{notice}</Notice>}
          {asks && !removed && !error && <p className="muted">{t('kept.counting')}</p>}
          {removed && shorter !== undefined && (lost.total
            ? <Notice tone="caution"><p>{t('kept.goes', { days: inDays(shorter) })}</p><ul>{lost.kinds.map(([kind, count]) => <li key={kind}>{t('kept.goesItem', { kind: nameOf(kind), count })}</li>)}</ul></Notice>
            : <p className="muted">{t('kept.goesNothing', { days: inDays(shorter) })}</p>)}
          {removed && newIdle !== undefined && <p>{t('kept.unusedGoes', { count: removed.builds ?? 0 })}</p>}
        </div>
        <Button disabled={busy || !changes || days === null || (limited && idle === null) || (asks && !removed)}>
          {lost.total ? t('kept.saveRemoving', { count: lost.total }) : t('kept.save')}</Button>
      </fieldset></form>}
    </Section>
    <Section level={3} title={t('kept.elsewhere')}>
      <ul><li>{t('kept.backups')}</li><li>{t('kept.copies')}</li></ul>
    </Section>
  </div>;
}
