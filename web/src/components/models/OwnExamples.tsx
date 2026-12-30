import { useEffect, useState } from 'react';
import { FileSpreadsheet, Undo2 } from 'lucide-react';
import { Badge, Button, Disclosure, Notice, Select } from '../ui';
import { savedExamples, type ExampleCheck, type ExampleRow, type ExamplesChange, type ExamplesReport } from '../../api/build-examples';
import type { DropReason, RowSplit } from '../../api/model-builds';
import { buildWords, checkWords } from '../../api/build-words';
import { TrainingFileInput, TrainingFileReview, type TrainingFile } from '../training/TrainingFileStep';
import { t, type MessageKey } from '../../i18n';
import './own-examples.css';
import { madeName } from '../../api/made-names';

/** Beside the description: a file or a saved dataset to build from. */
export function ChooseExamples({ token, source, saved, onSaved, disabled }: {
  token: string; source: TrainingFile; saved: string; onSaved(revision: string): void; disabled?: boolean;
}) {
  const [datasets, setDatasets] = useState<{ id: number; name: string }[]>([]);
  useEffect(() => {
    const controller = new AbortController();
    savedExamples(token, controller.signal).then(rows => { if (!controller.signal.aborted) setDatasets(rows); }).catch(() => undefined);
    return () => controller.abort();
  }, [token]);
  return <section className="own-choose" aria-labelledby="own-choose-title">
    <h3 id="own-choose-title"><FileSpreadsheet size={16} aria-hidden="true" />{t('own.title')}</h3>
    <p className="muted">{t('own.intro')}</p>
    <div className="own-choices">
      <TrainingFileInput source={source} label={t('own.file')} hint={t('own.fileHint')} disabled={disabled || !!saved} />
      {datasets.length > 0 && <Select label={t('own.saved')} value={saved} disabled={disabled || !!source.file} onChange={event => onSaved(event.target.value)}
        options={[{ value: '', label: t('own.savedNone') }, ...datasets.map(item => ({ value: String(item.id), label: item.name }))]} />}
    </div>
    {source.file && <div data-ui="actions"><Button type="button" size="sm" variant="quiet" disabled={disabled} onClick={() => source.change(null)}>{t('own.remove')}</Button></div>}
    <TrainingFileReview source={source} disabled={disabled} brief />
  </section>;
}

/** What became of every row, in counts that add up to the file. */
export function RowCounts({ split }: { split: RowSplit }) {
  const reasons = Object.entries(split.dropped) as [DropReason, number][];
  const leftOut = reasons.reduce((sum, [, count]) => sum + count, 0);
  return <div className="own-split">
    <dl>{([['file_rows', split.file_rows], ['train', split.train], ['test', split.test], ['left_out', leftOut], ['teacher', split.teacher]] as const).filter(([key]) => key !== 'test' || !split.fixed_test).map(([key, count]) =>
      <div key={key} data-count={key}><dt>{t(`own.${key}` as MessageKey)}</dt><dd>{count}</dd></div>)}</dl>
    {leftOut > 0 && <Disclosure summary={t('own.why')} variant="quiet"><ul>{reasons.map(([reason, count]) => <li key={reason}>{t(`own.drop.${reason}` as MessageKey)}: {count}</li>)}</ul></Disclosure>}
  </div>;
}

const TONE = { blocking: 'error', warning: 'caution', note: 'info' } as const;

function Rows({ rows }: { rows: ExampleRow[] }) {
  return <ul className="own-rows">{rows.map(row => <li key={row.row}>
    <span className="muted">{t('own.row', { row: row.row })}{row.copy_of ? `, ${t('own.copyOf', { row: row.copy_of })}` : ''}</span>
    <span dir="auto">{row.input || <em>{t('own.empty')}</em>}</span><strong dir="auto">{row.answer || <em>{t('own.empty')}</em>}</strong>
  </li>)}</ul>;
}

function Check({ check, disabled, onChange, onReplace }: { check: ExampleCheck; disabled?: boolean; onChange(change: ExamplesChange): void; onReplace(): void }) {
  const { action } = check;
  const groups = check.examples.filter(Array.isArray) as ExampleRow[][];
  const single = check.examples.filter(item => !Array.isArray(item)) as ExampleRow[];
  return <li data-severity={check.severity}><Notice tone={TONE[check.severity]}>
    <strong>{t(`own.severity.${check.severity}` as MessageKey)}: {t(`own.check.${check.code}` as MessageKey)}</strong>
    <p>{checkWords(check)}</p>
    {groups.map((group, index) => <div key={index} className="own-group"><Rows rows={group} /></div>)}
    {single.length > 0 && <Rows rows={single} />}
    <div data-ui="actions">
      {action.kind === 'exclude' ? <Button type="button" size="sm" disabled={disabled} onClick={() => onChange({ exclude: action.rows })}>{action.rows.length === 1 ? t('own.excludeOne') : t('own.exclude', { count: action.rows.length })}</Button>
        : action.kind === 'merge' ? <Button type="button" size="sm" disabled={disabled} onClick={() => onChange({ merge: { labels: action.labels, into: action.into } })}>{t('own.join', { label: action.into })}</Button>
          : <Button type="button" size="sm" disabled={disabled} onClick={onReplace}>{t('own.choose')}</Button>}
    </div>
  </Notice></li>;
}

/** The person's examples as the build will use them: counts, labels, and every problem with its one next step. */
export function ExamplesPanel({ report, sorting, disabled, canUndo, labelsKept, onChange, onUndo, onRemove, onReplace, onUseFile, onUseText }: {
  report: ExamplesReport; sorting: boolean; disabled?: boolean; canUndo: boolean; labelsKept: boolean;
  onChange(change: ExamplesChange): void; onUndo(): void; onRemove(): void; onReplace(): void; onUseFile?(): void; onUseText(): void;
}) {
  const { source, difference, checks } = report;
  return <section className="own-panel" aria-labelledby="own-panel-title">
    <header>
      <div><h3 id="own-panel-title">{t('own.report')}</h3><p className="muted" dir="auto">{t('own.version', { name: madeName(source.dataset_name), version: source.revision_no })}</p></div>
      <Button type="button" size="sm" variant="quiet" disabled={disabled} onClick={onRemove}>{t('own.remove')}</Button>
    </header>
    <RowCounts split={report.split} />
    {canUndo && <Notice tone="success" role="status" className="own-changed"><span>{t('own.changed', { version: source.revision_no })}</span>
      <Button type="button" size="sm" variant="quiet" disabled={disabled} onClick={onUndo}><Undo2 size={14} aria-hidden="true" />{t('own.undo')}</Button></Notice>}
    {difference && <section className="own-differ" aria-labelledby="own-differ-title">
      <h4 id="own-differ-title">{t('own.differ')}</h4>
      <dl><div><dt>{t('own.differFile')}</dt><dd dir="auto">{report.labels.map(item => item.label).join(', ')}</dd></div>
        <div><dt>{t('own.differText')}</dt><dd dir="auto">{difference.requested.join(', ')}</dd></div></dl>
      <p>{buildWords(difference.text)}</p>
      {labelsKept ? <p role="status">{t('own.kept')}</p> : null}
      <div data-ui="actions">
        {onUseFile && <Button type="button" size="sm" variant={labelsKept ? 'secondary' : 'primary'} disabled={disabled} onClick={onUseFile}>{t('own.useFile')}</Button>}
        {!labelsKept && <Button type="button" size="sm" disabled={disabled} onClick={onUseText}>{t('own.useText')}</Button>}
      </div>
    </section>}
    {sorting && report.labels.length > 0 && <table className="own-labels">
      <caption>{t('own.labels')}</caption>
      <thead><tr><th scope="col">{t('own.label')}</th><th scope="col">{t('own.rows')}</th></tr></thead>
      <tbody>{report.labels.map(item => <tr key={item.label}><th scope="row"><span dir="auto">{item.label}</span>{item.rare && <Badge tone="caution">{t('own.rare')}</Badge>}</th><td>{item.count}</td></tr>)}</tbody>
      {report.label_count > report.labels.length && <tfoot><tr><td colSpan={2}>{t('own.moreLabels', { count: report.label_count - report.labels.length })}</td></tr></tfoot>}
    </table>}
    <section className="own-checks" aria-labelledby="own-checks-title">
      <h4 id="own-checks-title">{t('own.checks')}</h4>
      {checks.length ? <ul>{checks.map((check, index) => <Check key={`${check.code}-${index}`} check={check} disabled={disabled} onChange={onChange} onReplace={onReplace} />)}</ul>
        : <p role="status">{t('own.checksNone', { count: report.split.file_rows })}</p>}
    </section>
  </section>;
}
