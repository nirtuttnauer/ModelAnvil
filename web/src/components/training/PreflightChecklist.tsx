import { Identifier, isOpaqueIdentifier } from '../shared/Identifier';
import { Button, Disclosure, StatusBadge } from '../ui';
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { CheckCircle2, CircleHelp, XCircle } from 'lucide-react';
import { DataInspector, dataLabel, TextContent } from '../shared/DataInspector';
import { CONVERSATION_NOTE, isConversation, learnedSummary, type EncodedSample } from '../../api/learned-tokens';
import { t } from '../../i18n';
import '../shared/workbench-components.css';

export interface PreflightReport {
  status: string; recipe_type: string; execution_mode: string; checked_at?: string;
  samples: EncodedSample[];
  checks: { check: string; category: string; status: string; blocking: boolean; reason: string; corrective_action?: string | null; detail?: Record<string, unknown> }[];
  estimate: { known: boolean; source: string; assumptions: string[]; units: Record<string, string | null>; currency: string | null; uncertainty: string;
    parameter_count?: number; total_tokens?: number; estimated_flops?: number; estimated_duration_seconds?: number;
    estimated_cost: { known: boolean; value?: number; reason?: string } };
  preflight_token: string | null; pins: Record<string, unknown> | null; requirements: Record<string, unknown>;
  budget: { unit: string; limit: string; committed: string; remaining: string; requested: number } | null;
  sample_count: number | null; capacity_note: string; expires_in_seconds: number; blocking_checks: string[];
  runtime_scope: { targets: { target_id: string; label: string; category: string; status: string; reason: string; corrective_action?: string | null }[]; available: string[]; unavailable: string[] };
}

export function PreflightChecklist({ report, busy, form, onLaunch, onRefresh, title = t('preflight.title'), launchLabel = t('preflight.start'), focusOnReport = true, compact = false }: {
  report: PreflightReport; busy?: boolean; form?: string; onLaunch?: () => void; onRefresh?: () => void; title?: string; launchLabel?: string;
  focusOnReport?: boolean; compact?: boolean;
}) {
  const panel = useRef<HTMLElement>(null);
  const deadline = useMemo(() => (report.checked_at && Number.isFinite(Date.parse(report.checked_at)) ? Date.parse(report.checked_at) : Date.now()) + report.expires_in_seconds * 1000, [report]);
  const [now, setNow] = useState(Date.now());
  useEffect(() => { if (focusOnReport) panel.current?.focus(); setNow(Date.now()); const timer = window.setInterval(() => setNow(Date.now()), 1000); return () => window.clearInterval(timer); }, [report, focusOnReport]);
  const expiryUnknown = !Number.isFinite(deadline);
  const expired = !expiryUnknown && now >= deadline;
  const ready = report.status === 'approved' && !!report.preflight_token && !expired && !expiryUnknown && !report.blocking_checks.length;
  const groups = [...new Set(report.checks.map(check => check.category))];
  const duration = report.estimate.estimated_duration_seconds;
  const finite = (value: unknown, transform?: (value: number) => ReactNode) => typeof value === 'number' && Number.isFinite(value) ? transform ? transform(value) : value.toLocaleString() : t('common.unknown');
  return <section ref={panel} tabIndex={-1} className="preflight-checklist" aria-label={title}>
    <div className="wb-row"><h2>{title}</h2><StatusBadge role="status" status={ready ? 'ready' : expired || expiryUnknown ? 'expired' : 'blocked'} label={expiryUnknown ? t('preflight.expiryUnknown') : expired ? t('preflight.expired') : ready ? t('preflight.ready') : report.status === 'approved' && !report.preflight_token ? t('preflight.noToken') : t('train.sweep.blockedBadge')} /></div>
    {report.blocking_checks.length > 0 && <p className="wb-error">{t('preflight.blocking', { checks: report.blocking_checks.map(dataLabel).join(', ') })}</p>}
    {compact && ready && <p>{t('preflight.allPassed')}</p>}
    <Disclosure summary={t('preflight.details')} open={!compact || !ready || report.checks.some(check => !['pass', 'passed'].includes(check.status))}>
    {groups.map(category => <section className="preflight-group" key={category} aria-label={`${dataLabel(category)} checks`}><h3>{dataLabel(category)}</h3><ul className="wb-checklist">{report.checks.filter(check => check.category === category).map(check => {
      const passed = ['pass', 'passed'].includes(check.status), failed = ['fail', 'failed'].includes(check.status);
      const Icon = passed ? CheckCircle2 : failed ? XCircle : CircleHelp;
      return <li key={check.check}><Icon size={20} aria-hidden="true" className={passed ? 'wb-success' : failed && check.blocking ? 'wb-error' : 'wb-warning'} /><div>
        <div className="wb-row"><strong title={check.check}>{dataLabel(check.check)}</strong><span>{passed ? t('preflight.passed') : failed ? check.blocking ? t('train.sweep.blockedBadge') : t('preflight.warning') : dataLabel(check.status)}</span></div>
        <p>{check.reason}</p>{check.corrective_action && <p className="wb-next-action"><strong>{t('preflight.nextStep')}</strong> {check.corrective_action}</p>}
        {check.detail && Object.keys(check.detail).length > 0 && <details><summary>{t('preflight.checkDetails')}</summary><DataInspector value={check.detail} /></details>}
      </div></li>;
    })}</ul></section>)}
    {!report.checks.length && <p className="wb-empty">{t('preflight.noChecks')}</p>}
    <div className="preflight-summary-grid"><section><h3>{t('preflight.requirements')}</h3><dl className="wb-facts">
      <div><dt>{t('advice.memory.runtime')}</dt><dd>{String(report.requirements.runtime ?? t('preflight.unresolved'))}</dd></div>
      <div><dt>{t('preflight.slots')}</dt><dd>{finite(report.requirements.cpu_slots)}</dd></div>
      <div><dt>{t('preflight.hostMemory')}</dt><dd>{finite(report.requirements.memory_bytes, value => `${value / 1048576} MiB`)}</dd></div>
      <div><dt>{t('preflight.storage')}</dt><dd>{finite(report.requirements.storage_bytes, value => `${(value / 1048576).toFixed(2)} MiB`)}</dd></div>
      {report.requirements.accelerator != null && <><div><dt>{t('preflight.gpus')}</dt><dd>{finite(report.requirements.gpu_count)}</dd></div><div><dt>{t('advice.precision')}</dt><dd>{String(report.requirements.precision ?? t('common.unknown'))}</dd></div></>}
    </dl>{report.requirements.storage_assumption != null && <p className="wb-muted">{String(report.requirements.storage_assumption)}</p>}
    {report.requirements.accelerator != null && <details><summary>{t('preflight.gpuSource')}</summary><DataInspector value={report.requirements.accelerator} /></details>}
    <details><summary>{t('preflight.recipeParams')}</summary><DataInspector value={{ config: report.requirements.config, optimizer: report.requirements.optimizer }} /></details></section>
    <section><h3>{t('preflight.estimate')}</h3><dl className="wb-facts"><div><dt>{t('train.cost.engine')}</dt><dd>{report.estimate.known && typeof duration === 'number' && Number.isFinite(duration) ? `${Number(duration.toPrecision(3))} ${report.estimate.units.duration || 'seconds'}` : t('preflight.noPilot')}</dd></div>
      <div><dt>{t('preflight.pairs')}</dt><dd>{finite(report.estimate.total_tokens)}</dd></div><div><dt>{t('preflight.cost')}</dt><dd>{report.estimate.estimated_cost.known && typeof report.estimate.estimated_cost.value === 'number' && Number.isFinite(report.estimate.estimated_cost.value) ? `${report.estimate.estimated_cost.value} ${report.estimate.currency || ''}` : t('preflight.unknownCost', { reason: report.estimate.estimated_cost.reason || t('preflight.noRate') })}</dd></div>
      {report.budget && <><div><dt>{t('preflight.requested')}</dt><dd>{report.budget.requested} {report.budget.unit}</dd></div><div><dt>{t('preflight.remainingLimit')}</dt><dd>{report.budget.remaining} / {report.budget.limit} {report.budget.unit}</dd></div><div><dt>{t('preflight.committed')}</dt><dd>{report.budget.committed} {report.budget.unit}</dd></div></>}
    </dl><p className="wb-muted">{report.estimate.source} · {t('preflight.uncertainty', { value: report.estimate.uncertainty })}</p>{report.estimate.assumptions.length > 0 && <details><summary>{t('preflight.assumptions')}</summary><ul>{report.estimate.assumptions.map((assumption, index) => <li key={index}>{assumption}</li>)}</ul></details>}</section></div>
    {!!report.samples.length && <details><summary>{t('preflight.samples', { total: report.sample_count ?? t('common.unknown'), shown: report.samples.length })}</summary>
      {report.samples.some(isConversation) && <p className="preflight-conversation-note">{CONVERSATION_NOTE}</p>}
      <ol className="preflight-samples">{report.samples.map((sample, index) => <li key={index}><strong>{sample.sample_id && !isOpaqueIdentifier(sample.sample_id) ? sample.sample_id : t('preflight.sample', { number: index + 1 })}</strong><Identifier value={sample.sample_id} label={t('preflight.sampleId')} /><p className="wb-muted">{learnedSummary(sample)}</p><TextContent text={sample.text_preview} />
        <details><summary>{isConversation(sample) ? t('preflight.tokenIdsLearned') : t('preflight.tokenIds')}</summary><div className="wb-token-ids">{sample.token_ids.map((token, i) => sample.learned?.[i]
          ? <code key={i} className="wb-token-learned" title={t('preflight.learnedToken')}>{token}</code> : <code key={i}>{token}</code>)}</div>
          {isConversation(sample) && <p className="wb-token-legend"><span className="wb-token-learned" aria-hidden="true" /> {t('preflight.learned')} <span aria-hidden="true" /> {t('preflight.context')}</p>}</details></li>)}</ol></details>}
    <details><summary>{t('preflight.pins')}</summary><DataInspector value={report.pins} /></details>
    </Disclosure>
    <p className="wb-muted">{report.capacity_note} {expired || expiryUnknown ? t('preflight.refreshApproval') : t('preflight.expiresIn', { minutes: Math.max(1, Math.ceil((deadline - now) / 60000)) })}</p>
    <div data-ui="actions">{onRefresh && <Button type="button" disabled={busy} onClick={onRefresh}>{t('preflight.again')}</Button>}{(form || onLaunch) && <Button form={form} type={form ? 'submit' : 'button'} variant="primary" disabled={busy || !ready} onClick={onLaunch}>{busy ? t('preflight.launching') : launchLabel}</Button>}</div>
  </section>;
}
