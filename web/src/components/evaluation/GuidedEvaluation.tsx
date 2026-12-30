import { shownModel, type BuiltVersionName } from '../../api/model-names';
import { useEffect, useRef, useState } from 'react';
import { apiRequest, errorMessage } from '../../api/client';
import { runHash } from '../../api/runs';
import { statusLabel } from '../../api/status';
import { Button, Notice } from '../ui';
import { t, tp } from '../../i18n';
import { madeName } from '../../api/made-names';

export interface GuidedEvaluationRun {
  run_id: string; status: string; candidate_model_version: number; baseline_model_version: number | null;
  candidate_name?: string; baseline_name?: string; candidate_built_version?: BuiltVersionName | null; baseline_built_version?: BuiltVersionName | null; suite_version: number; job?: string | null;
}
export interface GuidedEvaluationPreparation {
  evaluation: GuidedEvaluationRun;
  suite: { id: number; suite_version_id: string; suite_name: string; revision_no: number; cases_count: number; scorer_type: string; protected_role: string };
  launch: { pool: number; budget_policy_id: string; max_tokens: number; profile: string };
  warnings: string[]; labels: string[];
  cases: { case_id: string; input_prompt: string; expected_output: string; source_group_id: string }[];
}

export function GuidedEvaluation({ token, trainingRun, currentRun, suites = [], suiteVersion = '', suitesLoading = false, onPrepared, onQueued }: {
  token: string; trainingRun: string;
  suites?: GuidedEvaluationPreparation['suite'][]; suiteVersion?: string; suitesLoading?: boolean;
  currentRun?: GuidedEvaluationRun | null;
  onPrepared: (value: GuidedEvaluationPreparation) => void;
  onQueued: (value: GuidedEvaluationRun) => void;
}) {
  const [prepared, setPrepared] = useState<GuidedEvaluationPreparation | null>(null);
  const [busy, setBusy] = useState(false), [error, setError] = useState('');
  const request = useRef<AbortController | null>(null);
  const evaluation = currentRun?.run_id === prepared?.evaluation.run_id ? currentRun : prepared?.evaluation;
  const protectedSuites = suites.filter(suite => suite.protected_role === 'protected_eval' && suite.scorer_type === 'exact_match' && suite.cases_count > 0 && suite.cases_count <= 64);
  const missingSuite = !!suiteVersion && !protectedSuites.some(suite => suite.suite_version_id === suiteVersion);
  function chooseSuite(value: string) {
    const query = new URLSearchParams(window.location.hash.split('?')[1]);
    if (value) query.set('suite_version', value); else query.delete('suite_version');
    window.location.hash = `evaluation?${query}`;
  }
  useEffect(() => () => request.current?.abort(), []);
  async function prepare() {
    if (request.current) return;
    const controller = new AbortController(); request.current = controller; setBusy(true); setError('');
    try {
      const value = await apiRequest<GuidedEvaluationPreparation>(`/api/v1/training-runs/${trainingRun}/prepare-evaluation/`, token,
        { method: 'POST', body: JSON.stringify(suiteVersion ? { suite_version: suiteVersion } : {}), signal: controller.signal });
      if (controller.signal.aborted) return;
      setPrepared(value); onPrepared(value);
    } catch (failure) { if (!controller.signal.aborted) setError(errorMessage(failure)); }
    finally { if (!controller.signal.aborted) { setBusy(false); request.current = null; } }
  }
  async function queue() {
    if (!prepared || request.current) return;
    const controller = new AbortController(); request.current = controller; setBusy(true); setError('');
    try {
      const value = await apiRequest<GuidedEvaluationRun>(`/api/v1/evaluation-runs/${prepared.evaluation.run_id}/execute/`, token,
        { method: 'POST', body: JSON.stringify(prepared.launch), signal: controller.signal });
      if (controller.signal.aborted) return;
      setPrepared({ ...prepared, evaluation: value }); onQueued(value);
    } catch (failure) { if (!controller.signal.aborted) setError(errorMessage(failure)); }
    finally { if (!controller.signal.aborted) { setBusy(false); request.current = null; } }
  }
  return <section className="guided-evaluation" aria-labelledby="guided-evaluation-title" aria-busy={busy}>
    <div><h3 id="guided-evaluation-title">{t('geval.title')}</h3>
      <p>{t('geval.intro')}</p></div>
    {error && <Notice as="p" tone="error" role="alert">{error}</Notice>}
    {!prepared ? <><p className="muted">{t('geval.prepareHint')}</p>
      <label>{t('geval.examples')}<select value={suiteVersion} disabled={busy || suitesLoading} onChange={event => chooseSuite(event.target.value)}>
        <option value="">{t('geval.testSplit')}</option>
        {missingSuite && <option value={suiteVersion} disabled>{t('geval.savedUnavailable')}</option>}
        {protectedSuites.map(suite => <option key={suite.suite_version_id} value={suite.suite_version_id}>{madeName(suite.suite_name)} · r{suite.revision_no} · {tp('eval.caseCount', suite.cases_count)}</option>)}
      </select></label>
      <p className="muted">{t('geval.suiteHint')}</p>
      {missingSuite && !suitesLoading && <Notice as="p" tone="error" role="alert">{t('geval.incompatible')}</Notice>}
      <Button variant="primary" type="button" disabled={busy || suitesLoading || missingSuite} onClick={() => void prepare()}>{busy ? t('geval.preparing') : error ? t('geval.retry') : t('geval.prepare')}</Button></> : <>
      <dl className="guided-review"><div><dt>{t('eval.col.candidate')}</dt><dd>{shownModel({ name: prepared.evaluation.candidate_name, built_version: prepared.evaluation.candidate_built_version }) || t('geval.checkpoint')}</dd></div>
        <div><dt>{t('eval.col.baseline')}</dt><dd>{shownModel({ name: prepared.evaluation.baseline_name, built_version: prepared.evaluation.baseline_built_version }) || t('geval.startingModel')}</dd></div>
        <div><dt>{t('geval.protectedCases')}</dt><dd>{prepared.suite.cases_count} · {madeName(prepared.suite.suite_name)} · r{prepared.suite.revision_no}</dd></div>
        <div><dt>{t('geval.scoring')}</dt><dd>{t('geval.scoringValue', { tokens: String(prepared.launch.max_tokens) })}</dd></div></dl>
      {prepared.warnings.map(warning => <Notice as="p" key={warning}>{warning}</Notice>)}
      <details><summary>{t('geval.inspect')}</summary><p>{t('geval.allowed', { labels: prepared.labels.join(', ') || t('common.notReported') })}</p>
        {prepared.cases.map(item => <div className="evaluation-preview-case" key={item.case_id}><strong>{item.case_id}</strong><p>{item.input_prompt}</p><p>{t('geval.expected')} <strong>{item.expected_output}</strong></p></div>)}</details>
      {!evaluation?.job && evaluation?.status === 'pending' ? <div data-ui="actions"><Button variant="primary" type="button" disabled={busy} onClick={() => void queue()}>{busy ? t('geval.queueing') : t('geval.run')}</Button><p className="muted">{t('geval.runHint')}</p></div>
        : <p role="status">{t('geval.status', { status: statusLabel(evaluation?.status || '') })} <a href={runHash('evaluation', prepared.evaluation.run_id)}>{t('geval.openProgress')}</a></p>}
    </>}
  </section>;
}
