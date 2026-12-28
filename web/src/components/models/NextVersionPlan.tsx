import { useEffect, useId, useState } from 'react';
import { Hammer } from 'lucide-react';
import { Button, Disclosure, KeyValueList, Notice, Radio, Select } from '../ui';
import { errorMessage } from '../../api/client';
import { listTeachers, type BuildDetail, type TeacherChoice as LocalModel } from '../../api/model-builds';
import { minutesRange, THIS_COMPUTER } from '../../api/model-spec';
import { previewNext, startNext, type Conflict, type NextPlan, type PlanRow, type RowSource, type Settling } from '../../api/next-versions';
import { t, tp, type MessageKey } from '../../i18n';
import { TeacherChoice } from './TeacherChoice';

/** "version 1, which is live": what a next version is measured against. */
export function otherVersion(against: 'base' | 'live' | 'previous' | undefined, version: number | null | undefined): string {
  if (against === 'live') return version ? t('improve.other.live', { version }) : t('improve.other.liveUnknown');
  return t('improve.other.previous', { version: version ?? '' });
}

/** What the next version would learn, what stays the same, and every contradiction to settle. It starts only what is on the screen. */
export function NextVersionPlan({ token, modelId, revision, onClose, onStarted }: {
  token: string; modelId: string; /** Changes when the corrections do, so the plan is made again. */ revision?: unknown; onClose(): void; onStarted(build: BuildDetail): void;
}) {
  const id = useId();
  const [plan, setPlan] = useState<NextPlan | null>(null), [error, setError] = useState(''), [busy, setBusy] = useState(false), [again, setAgain] = useState(0);
  const [settled, setSettled] = useState<Record<string, Settling>>({}), [more, setMore] = useState(0);
  const [teacher, setTeacher] = useState(''), [local, setLocal] = useState<LocalModel[] | null>(null);
  const choices = { settled, more_rows: more, ...(more ? { teacher_model: teacher || THIS_COMPUTER } : {}) };
  const asked = JSON.stringify(choices);

  useEffect(() => {
    const controller = new AbortController(); setBusy(true);
    previewNext(token, modelId, JSON.parse(asked), controller.signal).then(found => { setPlan(found); setBusy(false); })
      .catch(e => { if (!controller.signal.aborted) { setError(errorMessage(e)); setBusy(false); } });
    return () => controller.abort();
  }, [token, modelId, revision, asked, again]);
  useEffect(() => {
    if (!more || local) return;
    const controller = new AbortController();
    listTeachers(token, controller.signal).then(rows => setLocal(rows.filter(row => row.owned_by !== 'external-provider'))).catch(() => undefined);
    return () => controller.abort();
  }, [token, more, local]);

  async function start() {
    if (!plan) return;
    setBusy(true); setError('');
    try { onStarted(await startNext(token, modelId, choices, plan.digest)); }
    catch (e) { setError(errorMessage(e)); setBusy(false); setAgain(count => count + 1); }  // it may have changed, so show it as it is now
  }

  if (!plan) return <div className="next-plan">{error ? <Notice tone="error" role="alert">{error}</Notice> : <p className="muted" role="status">{t('improve.next.loading')}</p>}
    <div data-ui="actions"><Button type="button" variant="quiet" onClick={onClose}>{t('common.cancel')}</Button></div></div>;
  const time = plan.minutes && minutesRange([plan.minutes.low, plan.minutes.high]);
  return <section className="next-plan" aria-labelledby={id} aria-busy={busy}>
    <h4 id={id}>{t('improve.next.title', { version: plan.version })}</h4>
    <div className="next-halves">
      <section aria-labelledby={`${id}-new`}><h5 id={`${id}-new`}>{t('improve.next.new')}</h5>
        {plan.added.length ? <Disclosure variant="quiet" summary={tp('improve.next.fixes', plan.added.length)}><ul className="next-rows" tabIndex={0}>{plan.added.map(row => <Row key={row.id} message={row.message} answer={row.answer} />)}</ul></Disclosure>
          : <p>{t('improve.next.noFixes')}</p>}
        <Rows rows={plan.replaced} summary="improve.next.replaced" />
        <Rows rows={plan.left_out} summary="improve.next.leftOut" />
        <Select label={t('improve.next.more')} hint={t('improve.next.moreHint')} value={String(more)} disabled={busy} onChange={e => setMore(Number(e.target.value))}
          options={plan.more_rows_choices.map(count => ({ value: String(count), label: count || t('improve.next.moreNone') }))} />
      </section>
      <section aria-labelledby={`${id}-same`}><h5 id={`${id}-same`}>{t('improve.next.same')}</h5>
        <KeyValueList items={[
          ...(plan.job.labels.length ? [{ key: 'job', label: t('improve.next.job'), value: <span dir="auto">{plan.job.labels.join(', ')}</span> }] : []),
          { key: 'rows', label: t('improve.next.rows'), value: t('improve.next.rowsKept', { kept: plan.rows.kept, before: plan.rows.before, version: plan.base.version }) },
          { key: 'test', label: t('improve.next.test'), value: <span dir="auto">{t('improve.next.testValue', plan.test)}</span> },
          { key: 'from', label: t('improve.next.from'), value: t('improve.next.fromValue', { name: plan.base_model }) },
        ]} />
      </section>
    </div>
    {more > 0 && <TeacherChoice value={teacher || THIS_COMPUTER} local={local} localTerms={plan.teachers.find(item => item.where === 'this_computer')?.model_terms}
      outside={plan.teachers.filter(item => item.where === 'outside')} disabled={busy} onChange={setTeacher} />}
    {plan.conflicts.length > 0 && <section className="next-conflicts" aria-labelledby={`${id}-conflicts`}>
      <h5 id={`${id}-conflicts`}>{tp('improve.next.conflicts', plan.conflicts.length)}</h5><p className="muted">{t('improve.next.conflictsHint')}</p>
      {plan.conflicts.map(item => <Settle key={item.fix} item={item} value={settled[item.fix] ?? item.choice} disabled={busy} onChange={value => setSettled(current => ({ ...current, [item.fix]: value }))} />)}
    </section>}
    {plan.few_fixes && !more && <Notice tone="caution">{t('improve.next.few')}</Notice>}
    {time && <p>{t(time.unit === 'hours' ? 'improve.next.hours' : 'improve.next.minutes', { low: time.low, high: time.high })}{plan.minutes?.measured ? `, ${t('improve.next.measured')}` : ''}.</p>}
    <p>{t('improve.next.then', { other: otherVersion(plan.compared.kind, plan.compared.version) })}</p>
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    <div data-ui="actions">
      <Button type="button" variant="primary" disabled={busy || !plan.ready} onClick={() => void start()}><Hammer size={16} aria-hidden="true" />{t('improve.next.start', { version: plan.version })}</Button>
      <Button type="button" variant="quiet" onClick={onClose}>{t('common.cancel')}</Button>
      {!plan.ready && <span role="status">{plan.open_conflicts ? tp('improve.next.settleFirst', plan.open_conflicts) : t('improve.next.nothing')}</span>}
    </div>
  </section>;
}

const sourceWords = (source: RowSource) => source.kind === 'version' ? t('improve.next.source.version', { version: source.version }) : t('improve.next.source.fix');

function Row({ message, answer, note }: { message: string; answer: string; note?: string }) {
  return <li><span dir="auto">{message}</span> <strong dir="auto">{answer}</strong>{note && <small className="muted">{note}</small>}</li>;
}

function Rows({ rows, summary }: { rows: (PlanRow & { reason?: string })[]; summary: string }) {
  if (!rows.length) return null;
  return <Disclosure variant="quiet" summary={tp(summary, rows.length)}><ul className="next-rows" tabIndex={0}>{rows.map((row, index) => <Row key={index} message={row.message} answer={row.answer}
    note={[sourceWords(row.source), row.reason ? t(`improve.next.reason.${row.reason}` as MessageKey) : ''].filter(Boolean).join(' · ')} />)}</ul></Disclosure>;
}

function Settle({ item, value, disabled, onChange }: { item: Conflict; value: Settling | null; disabled: boolean; onChange(value: Settling): void }) {
  const id = useId(), earlier = [...new Set(item.earlier.map(row => row.answer))].join(', ');
  return <fieldset disabled={disabled} data-settled={value ? true : undefined}><legend dir="auto">{item.input}</legend>
    <Radio name={id} checked={value === 'correction'} onChange={() => onChange('correction')} label={t('improve.next.settle.correction', { answer: item.answer })} hint={t('improve.next.settle.correctionHint')} />
    <Radio name={id} checked={value === 'earlier'} onChange={() => onChange('earlier')} label={t('improve.next.settle.earlier', { answer: earlier })} hint={`${t('improve.next.settle.earlierHint')} ${[...new Set(item.earlier.map(row => sourceWords(row.source)))].join(', ')}.`} />
    {!item.same && <Radio name={id} checked={value === 'both'} onChange={() => onChange('both')} label={t('improve.next.settle.both')} hint={t('improve.next.settle.bothHint', { message: item.earlier[0]?.input ?? '' })} />}
  </fieldset>;
}
