import { useEffect, useId, useState } from 'react';
import { ArrowUpRight, GraduationCap, X } from 'lucide-react';
import { Badge, Button, Checkbox, Disclosure, LinkButton, Notice } from '../ui';
import { errorMessage } from '../../api/client';
import { assignFixes, chooseFix, readFixes, removeFix, reportHash, type FixState, type ModelFix, type ModelFixes as Fixes, type RefusedExample } from '../../api/next-versions';
import type { BuildDetail } from '../../api/model-builds';
import { t, tp, type MessageKey } from '../../i18n';
import { useReviewOnly } from '../access/Access';
import { NextVersionPlan } from './NextVersionPlan';
import './next-version.css';

const STATES: FixState[] = ['chosen', 'waiting', 'building', 'used'];
type Giving = { which: { examples: string[] } | { from: string }; count: number };

/** The corrections of one model, and the way to its next version. ``onStarted`` gets the build of that version. */
export function ModelFixes({ token, modelId, refreshKey, onStarted }: { token: string; modelId: string; refreshKey?: unknown; onStarted(build: BuildDetail): void }) {
  const id = useId(), reviewOnly = useReviewOnly();
  const [data, setData] = useState<Fixes | null>(null);
  const [error, setError] = useState(''), [busy, setBusy] = useState(false), [planning, setPlanning] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    readFixes(token, modelId, controller.signal).then(found => { setData(found); setError(''); }).catch(e => { if (!controller.signal.aborted) setError(errorMessage(e)); });
    return () => controller.abort();
  }, [token, modelId, refreshKey]);

  async function change<T extends Fixes>(work: () => Promise<T>): Promise<T | null> {
    setBusy(true); setError('');
    try { const next = await work(); setData(next); return next; } catch (e) { setError(errorMessage(e)); return null; } finally { setBusy(false); }
  }

  const building = data?.fixes.find(fix => fix.state === 'building')?.version;
  return <section className="next-version" aria-labelledby={id}>
    <header><h3 id={id}>{t('improve.title')}</h3><p className="muted">{t('improve.intro')}</p></header>
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {!data ? !error && <p className="muted" role="status">{t('improve.loading')}</p> : <>
      {data.fixes.length === 0 ? <div className="next-empty"><p>{t('improve.empty')}</p><LinkButton size="sm" href="#inbox">{t('improve.openInbox')}</LinkButton></div> : <>
        <ul className="next-counts">{STATES.filter(state => data.counts[state]).map(state => <li key={state}><strong>{data.counts[state]}</strong> {t(`improve.count.${state}`)}</li>)}</ul>
        <ul className="next-fixes" tabIndex={0} aria-label={t('improve.title')}>{data.fixes.map(fix => <FixRow key={fix.id} fix={fix} disabled={busy || reviewOnly}
          onChoose={chosen => void change(() => chooseFix(token, modelId, fix.id, chosen))} onRemove={() => void change(() => removeFix(token, modelId, fix.id))} />)}</ul>
      </>}
      {!reviewOnly && data.unassigned.groups.length > 0 && <Unassigned data={data} busy={busy} onGive={which => change(() => assignFixes(token, modelId, which))} />}
      {!reviewOnly && (building ? <p className="muted">{t('improve.busy', { version: building })}</p>
        : planning ? <NextVersionPlan token={token} modelId={modelId} revision={data} onClose={() => setPlanning(false)} onStarted={build => { setPlanning(false); onStarted(build); void change(() => readFixes(token, modelId)); }} />
          : <div data-ui="actions"><Button type="button" variant={data.counts.chosen ? 'primary' : 'secondary'} onClick={() => setPlanning(true)}><GraduationCap size={16} aria-hidden="true" />{t('improve.plan')}</Button>
            <span className="muted">{t('improve.planHint')}</span></div>)}
    </>}
  </section>;
}

function FixRow({ fix, disabled, onChoose, onRemove }: { fix: ModelFix; disabled: boolean; onChoose(chosen: boolean): void; onRemove(): void }) {
  const open = fix.state === 'chosen' || fix.state === 'waiting';
  return <li data-state={fix.state}>
    {open && <input type="checkbox" checked={fix.state === 'chosen'} disabled={disabled} aria-label={t('improve.choose', { message: fix.message })} onChange={e => onChoose(e.target.checked)} />}
    <div><p dir="auto">{fix.message}</p><p className="next-answer"><span className="muted">{t('improve.correct')}:</span> <strong dir="auto">{fix.answer}</strong></p></div>
    <div className="next-fix-actions">
      {!open && <Badge tone={fix.state === 'used' ? 'success' : 'running'}>{t(`improve.state.${fix.state}` as MessageKey, { version: fix.version ?? '' })}</Badge>}
      {fix.report_id && <LinkButton size="sm" variant="quiet" href={reportHash(fix.report_id)}>{t('improve.report')}<ArrowUpRight size={14} aria-hidden="true" /></LinkButton>}
      {open && <Button type="button" size="sm" variant="quiet" icon disabled={disabled} aria-label={`${t('improve.remove')}: ${fix.message}`} title={t('improve.remove')} onClick={onRemove}><X size={14} aria-hidden="true" /></Button>}
    </div>
  </li>;
}

/** Examples saved before corrections belonged to a model. Nothing is given to this one until the person confirms. */
function Unassigned({ data, busy, onGive }: { data: Fixes; busy: boolean; onGive(which: Giving['which']): Promise<{ added: number; refused: RefusedExample[] } | null> }) {
  const [picked, setPicked] = useState<Set<string>>(new Set()), [giving, setGiving] = useState<Giving | null>(null);
  const [result, setResult] = useState<{ added: number; refused: RefusedExample[] } | null>(null);
  const { groups, examples } = data.unassigned, total = groups.reduce((sum, group) => sum + group.count, 0);
  const pick = (id: string, on: boolean) => { setGiving(null); setPicked(current => { const next = new Set(current); if (on) next.add(id); else next.delete(id); return next; }); };
  const give = async () => { const done = giving && await onGive(giving.which); if (done) { setResult(done); setGiving(null); setPicked(new Set()); } };
  return <Disclosure summary={tp('improve.old.summary', total)} variant="quiet"><div className="next-old">
    <p className="muted">{t('improve.old.intro')}</p>
    <div data-ui="actions">{groups.map(group => <Button key={group.name} type="button" size="sm" disabled={busy} onClick={() => setGiving({ which: { from: group.name }, count: group.count })}>
      {t('improve.old.all', { count: group.count, name: group.name || t('improve.old.noName') })}</Button>)}</div>
    <ul className="next-fixes" tabIndex={0} aria-label={tp('improve.old.summary', total)}>{examples.map(row => <li key={row.id}>
      <Checkbox checked={picked.has(row.id)} disabled={busy} onChange={e => pick(row.id, e.target.checked)} label={<span dir="auto">{row.message}</span>}
        hint={<><span dir="auto">{row.answer}</span>{row.from && <> · {row.from}</>}</>} /></li>)}</ul>
    {picked.size > 0 && <div data-ui="actions"><Button type="button" size="sm" disabled={busy} onClick={() => setGiving({ which: { examples: [...picked] }, count: picked.size })}>{tp('improve.old.pick', picked.size)}</Button></div>}
    {giving && <Notice tone="info" role="status"><p>{tp('improve.old.confirm', giving.count)}</p>
      <div data-ui="actions"><Button type="button" variant="primary" size="sm" disabled={busy} onClick={() => void give()}>{t('improve.old.give')}</Button>
        <Button type="button" variant="quiet" size="sm" disabled={busy} onClick={() => setGiving(null)}>{t('common.cancel')}</Button></div></Notice>}
    {result && <Notice tone={result.refused.length ? 'caution' : 'success'} role="status"><p>{tp('improve.old.added', result.added)}</p>
      {result.refused.length > 0 && <><p>{tp('improve.old.refused', result.refused.length)}</p><ul>{result.refused.map(row => <li key={row.id}><span dir="auto">{row.message}</span>: {row.reason}</li>)}</ul></>}</Notice>}
  </div></Disclosure>;
}
