import { Button, Notice, RecordTable } from '../ui';
import { useEffect, useState } from 'react';
import { apiRequest, errorMessage } from '../../api/client';
import { columnMappingError, needsColumns, sameColumns, exampleText, healthFix, healthVerdict, issueText, labelShares, lengthSummary, mappingFields, type DatasetHealth, type FixCode, type TrainingColumnMapping, type TrainingDatasetValidation, type TrainingSampleRow, type TrainingSourceInspection } from '../../api/training-dataset';
import { t, tp } from '../../i18n';
import './training-dataset-preview.css';

export function TrainingSourcePreview({ inspection, mapping, onChange, disabled, brief }: {
  inspection: TrainingSourceInspection; mapping: TrainingColumnMapping; onChange: (value: TrainingColumnMapping) => void; disabled: boolean;
  /** Leave out how each kind of record trains, for a page that explains its own next step. */ brief?: boolean;
}) {
  const problem = columnMappingError(mapping, inspection.columns);
  const fields = mappingFields(mapping.mode);
  const fieldControl = (field: typeof fields[number]) => <label key={field.key}>{field.required ? `${field.label} *` : t('rows.optional', { label: field.label })}<select value={mapping[field.key] || ''} required={field.required} disabled={disabled} onChange={event => onChange({ ...mapping, [field.key]: event.target.value })}><option value="">{field.required ? t('rows.select') : field.key === 'group_field' ? t('rows.groupAuto') : t('rows.leaveOut')}</option>{inspection.columns.map(column => <option key={column} value={column}>{column}</option>)}</select></label>;
  return <section className="training-dataset-preview" aria-label={t('rows.preview')}>
    <h3>{t('rows.source')}</h3><p>{t('rows.size', { rows: inspection.row_count, columns: inspection.columns.length })}</p>
    {inspection.labeling_export && <Notice as="p" tone="info" role="status"><strong>{t('rows.export', { tool: inspection.labeling_export.tool_name })}</strong> {inspection.labeling_export.message} {t('rows.human')}</Notice>}
    <div className="training-sample-table" role="region" aria-label={t('rows.sample')} tabIndex={0}><RecordTable><caption>{t('rows.limits')}</caption><thead><tr><th scope="col">{t('rows.row')}</th>{inspection.columns.map(column => <th scope="col" key={column}>{column}</th>)}</tr></thead><tbody>{inspection.sample_rows.map((row, index) => <tr key={index}><th scope="row" data-label={t('rows.row')}>{index + 1}</th>{inspection.columns.map(column => <td key={column} data-label={column}>{row[column] ?? t('rows.missing')}</td>)}</tr>)}</tbody></RecordTable></div>
    <h3>{t('rows.map')}</h3>
    {needsColumns(inspection, mapping) ? <Notice as="p" tone="caution" role="status">{t('rows.choose')}</Notice>
      : inspection.mapping_guessed && mapping.prompt_field && mapping.response_field && sameColumns(mapping, inspection.recommended_mapping) && <Notice as="p" tone="info" role="status">{t('rows.guessed', { message: mapping.prompt_field, answer: mapping.response_field })}</Notice>}
    <div className="training-column-mapping">
      <label>{t('rows.mode')}<select value={mapping.mode} disabled={disabled} onChange={event => onChange({ mode: event.target.value as TrainingColumnMapping['mode'] })}><option value="auto">{t('rows.mode.auto')}</option><option value="prompt_response">{t('rows.mode.prompt_response')}</option><option value="messages">{t('rows.mode.messages')}</option><option value="text">{t('rows.mode.text')}</option></select></label>
      {fields.filter(field => field.required).map(fieldControl)}
    </div>
    {fields.some(field => !field.required) && <details className="training-mapping-options"><summary>{t('rows.options')}</summary><div className="training-column-mapping">{fields.filter(field => !field.required).map(fieldControl)}</div></details>}
    {problem && <p className="error-text" role="status">{problem}</p>}
    {!brief && <p className="muted">{mapping.mode === 'text' ? t('rows.trains.text') : t('rows.trains.chat')} {t('rows.trains.review')}</p>}
  </section>;
}

export function TrainingSampleRows({ rows, caption = t('rows.prepared.caption') }: { rows: TrainingSampleRow[]; caption?: string }) {
  return <div className="training-sample-table" role="region" aria-label={t('rows.prepared.sample')} tabIndex={0}><RecordTable><caption>{caption}</caption><thead><tr><th scope="col">{t('rows.prepared.example')}</th><th scope="col">{t('rows.prepared.input')}</th><th scope="col">{t('rows.prepared.target')}</th><th scope="col">{t('rows.prepared.split')}</th></tr></thead><tbody>{rows.slice(0, 5).map((row, index) => <tr key={row.sample_id || index}><th scope="row" data-label={t('rows.prepared.example')}>{index + 1}</th><td data-label={t('rows.prepared.input')}>{(row.blocks || []).filter(block => block.role && block.role !== 'assistant').map(block => `${block.role}: ${block.text || ''}`).join('\n\n') || t('rows.prepared.noPrompt')}</td><td data-label={t('rows.prepared.target')}>{(row.blocks || []).filter(block => !block.role || block.role === 'assistant').map(block => block.text || t('rows.prepared.block', { type: block.type || t('rows.prepared.notText') })).join('\n\n') || t('rows.prepared.noTarget')}</td><td data-label={t('rows.prepared.split')}>{row.assigned_split || t('value.none')}</td></tr>)}</tbody></RecordTable></div>;
}

/** The server's own English reads left to right, also inside a Hebrew page. */
function IssueText({ issue, health }: { issue: TrainingDatasetValidation['issues'][number]; health?: DatasetHealth }) {
  const text = issueText(issue, health);
  return <p dir={text === issue.message ? 'auto' : undefined}>{text}</p>;
}

export function DatasetValidationWarnings({ report, checking, onFix, fixing = false }: {
  report: TrainingDatasetValidation | null; checking: boolean; onFix?: (code: FixCode, rows: number[]) => void; fixing?: boolean;
}) {
  return <section id="training-dataset-validation" className="training-dataset-validation" aria-label={t('rows.checks')} aria-busy={checking}>
    <h3>{t('rows.checks')}</h3>
    <p role="status">{checking ? t('rows.checking') : !report ? t('rows.notChecked') : report.invalid_rows ? t('rows.invalid', { invalid: report.invalid_rows, total: report.checked_rows }) : report.issues.length ? t('rows.warnings', { total: report.checked_rows }) : t('rows.clean', { total: report.checked_rows })}</p>
    {report && !checking && <>
      <dl className="training-validation-counts">{([[t('rows.count.missing'), report.missing_value_rows], [t('rows.count.duplicate'), report.duplicate_rows], [t('rows.count.formatting'), report.formatting_error_rows]] as [string, number][]).concat(report.health ? [[t('rows.count.conflicting'), report.health.conflicting_rows], [t('rows.count.near'), report.health.near_duplicate_rows]] : []).map(([label, count]) => <div key={label}><dt>{label}</dt><dd>{count}</dd></div>)}</dl>
      {report.issues.map((issue, index) => <Notice tone={issue.severity === 'error' ? 'error' : 'caution'} key={`${issue.code}-${index}`}>
        <strong>{tp(issue.severity === 'error' ? 'rows.fix' : 'rows.warning', issue.count)}</strong><IssueText issue={issue} health={report.health} />
        {issue.rows.length > 0 && <p>{issue.count > issue.rows.length ? t('rows.where.first', { rows: issue.rows.join(', '), shown: issue.rows.length }) : tp('rows.where', issue.rows.length, { rows: issue.rows.join(', ') })}</p>}
        {issue.examples && <ul>{issue.examples.map(example => <li key={example.row}>{t('rows.example', { row: example.row, text: exampleText(issue, example) })}</li>)}</ul>}
        {(() => { const fix = onFix && (issue.code !== 'missing_values' || issue.severity === 'error') && healthFix(report.health, issue.code); return fix && <div data-ui="actions"><Button type="button" size="sm" disabled={fixing} onClick={() => onFix!(fix.code, fix.rows)}>{fix.label}</Button></div>; })()}
      </Notice>)}
      {report.health && <DatasetHealthSummary health={report.health} />}
      <p className="muted">{t('rows.footnote')}</p>
    </>}
  </section>;
}

function DatasetHealthSummary({ health }: { health: DatasetHealth }) {
  const shares = health.labels ? labelShares(health.labels) : [];
  return <div className="dataset-health" aria-label={t('rows.about')}>
    <h4>{t('rows.about')}</h4>
    <p>{healthVerdict(health)}</p>
    {health.length && <p className="muted">{lengthSummary(health.length)}</p>}
    {shares.length > 1 && <>
      <h5>{t('rows.balance')}</h5>
      <ul className="dataset-health-labels">{shares.map(item => <li key={item.label}>
        <span className="dataset-health-label">{item.label}</span>
        <span className="dataset-health-bar" aria-hidden="true"><span style={{ inlineSize: `${Math.max(item.percent, 1)}%` }} /></span>
        <span className="dataset-health-count">{item.count} · {item.percent}%</span>
      </li>)}</ul>
    </>}
  </div>;
}

export function PreparedDatasetPreview({ revisionId, token }: { revisionId: string; token: string }) {
  const [result, setResult] = useState<{ rows: TrainingSampleRow[]; total: number; report?: { drop_reason_counts?: Record<string, number> }; recipe?: { extraction?: { source_mapping?: TrainingColumnMapping } } } | null>(null);
  const [error, setError] = useState('');
  useEffect(() => {
    const controller = new AbortController(); setResult(null); setError('');
    void apiRequest<NonNullable<typeof result>>(`/api/v1/dataset-revisions/${encodeURIComponent(revisionId)}/inspect/`, token, { signal: controller.signal })
      .then(value => { if (!controller.signal.aborted) setResult(value); }).catch(e => { if (!controller.signal.aborted) setError(errorMessage(e)); });
    return () => controller.abort();
  }, [revisionId, token]);
  return <section className="training-dataset-preview" aria-label={t('rows.prepared.title')}><h3>{t('rows.prepared.heading')}</h3>
    {error ? <p role="status">{t('rows.prepared.unavailable', { error })}</p> : !result ? <p role="status">{t('rows.prepared.loading')}</p> : <><p>{t('rows.prepared.total', { count: result.total })}</p>{!!result.report?.drop_reason_counts?.['duplicate.exact'] && <Notice as="p" className="notice">{t('rows.prepared.duplicates', { count: result.report.drop_reason_counts['duplicate.exact'] })}</Notice>}{result.recipe?.extraction?.source_mapping && <dl className="training-mapping-summary">{Object.entries(result.recipe.extraction.source_mapping).map(([key, value]) => <div key={key}><dt>{key.replaceAll('_', ' ')}</dt><dd>{value}</dd></div>)}</dl>}{result.rows.length ? <TrainingSampleRows rows={result.rows} /> : <p>{t('rows.prepared.none')}</p>}</>}
  </section>;
}
