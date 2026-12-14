import { Identifier } from '../components/shared/Identifier';
import { Button, Disclosure, DisclosureGroup, KeyValueList, Section, LinkButton, MultilineControl, Notice, RecordTable, StatusBadge, When } from '../components/ui';
import { TrainingReport } from '../components/run-detail/TrainingReport';
import { ModelPassport } from '../components/run-detail/ModelPassport';
import { RunMetrics } from '../components/run-detail/RunMetrics';
import { RunCheckpoints } from '../components/run-detail/RunCheckpoints';
import { RunLinks } from '../components/run-detail/RunLinks';
import type { Attempt, RunDetail } from '../api/run-detail';
import { useDraft, DraftIndicator } from '../components/shared/Draft';
import { DataInspector } from '../components/shared/DataInspector';
import { useCallback, useEffect, useRef, useState } from 'react';
import { apiPage, apiRequest, errorMessage, getActiveProjectId, nextPagePath, type ApiPage } from '../api/client';
import { retireFirstRun } from '../api/first-run';
import { attemptsPath, detailPath, runHash, sourceHash, type RunKind } from '../api/runs';
import { ResourceState } from '../components/shared/ResourceState';
import { statusLabel } from '../api/status';
import { EventTimeline } from '../components/shared/Charts';
import { t, type MessageKey } from '../i18n';
import { ArrowLeft, RefreshCw } from 'lucide-react';
import './styles/runs.css';

const POLL_MS = 5000;
const MAX_POLL_MS = 30000;
const TERMINAL = ['completed', 'failed', 'cancelled', 'succeeded'];
const KIND_LABEL: Record<RunKind, MessageKey> = { training: 'run.kind.training', evaluation: 'run.kind.evaluation', job: 'run.kind.job' };
const BACK: Record<RunKind, { hash: string; label: MessageKey }> = { training: { hash: '#training', label: 'run.back.training' }, evaluation: { hash: '#evaluation', label: 'run.back.evaluation' }, job: { hash: '#workflows', label: 'run.back.workflows' } };

function age(from: number | null, now: number) {
  if (from === null) return t('run.age.never');
  const seconds = Math.max(0, Math.round((now - from) / 1000));
  if (seconds < 60) return t('run.age.seconds', { value: seconds });
  const minutes = Math.round(seconds / 60);
  return minutes < 60 ? t('run.age.minutes', { value: minutes }) : t('run.age.hours', { value: Math.round(minutes / 60) });
}

/** Relative time that ticks on its own, so the rest of the page does not re-render every second. */
function RelativeTime({ from, prefix, suffix = '' }: { from: number | null; prefix: string; suffix?: string }) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, []);
  return <>{prefix} {age(from, now)}{suffix}</>;
}

export function RunDetailPage({
  token,
  refreshKey = 0,
  kind,
  runId,
}: {
  token: string;
  refreshKey?: number;
  kind: RunKind;
  runId: string;
}) {
  const [detail, setDetail] = useState<RunDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [updatedAt, setUpdatedAt] = useState<number | null>(null);
  const [staleNow, setStaleNow] = useState(() => Date.now());
  const [pollMs, setPollMs] = useState(POLL_MS);
  const [attempts, setAttempts] = useState<Attempt[]>([]);
  const [attemptsNext, setAttemptsNext] = useState<string | null>(null);
  const attemptsInitialized = useRef(false);
  const [attemptsError, setAttemptsError] = useState<string | null>(null);
  const [attemptsLoading, setAttemptsLoading] = useState(false);
  const [fullMetrics, setFullMetrics] = useState<Record<string, unknown>[] | null>(null);
  const [historyError, setHistoryError] = useState('');
  const [busy, setBusy] = useState(false);
  const [recoveryReview, setRecoveryReview] = useState<{ available: boolean; blocked_by: string[]; checkpoint_id: string; step: number; remaining_steps: number; policy_id: string; pins: Record<string, unknown>; replay_limits: string } | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [cancelRequested, setCancelRequested] = useState(false);
  const noteDraft = useDraft('run-note', { note: '' }, `${kind}:${runId}`);
  const [note, setNote] = noteDraft.field('note');
  const hasDetail = useRef(false);

  const load = useCallback(
    async (signal?: AbortSignal, quiet = false) => {
      if (!quiet) setLoading(true);
      try {
        const next = await apiRequest<RunDetail>(detailPath(kind, runId), token, { signal });
        if (signal?.aborted) return;
        hasDetail.current = true;
        setDetail(next);
        if (kind === 'training' && next.observed.state === 'completed') retireFirstRun(getActiveProjectId());
        setError(null);
        setConnectionError(null);
        setUpdatedAt(Date.now());
        setPollMs(POLL_MS);
      } catch (failure) {
        if (signal?.aborted) return;
        if (quiet && hasDetail.current) {
          setConnectionError(errorMessage(failure));
          setPollMs((value) => Math.min(value * 2, MAX_POLL_MS));
        } else {
          setError(errorMessage(failure));
          setDetail(null);
          hasDetail.current = false;
        }
      } finally {
        if (!signal?.aborted && !quiet) setLoading(false);
      }
    },
    [token, kind, runId]
  );

  useEffect(() => {
    const controller = new AbortController();
    hasDetail.current = false;
    setDetail(null);
    setError(null);
    setConnectionError(null);
    setUpdatedAt(null);
    setPollMs(POLL_MS);
    setAttempts([]);
    setAttemptsNext(null);
    setAttemptsError(null);
    setCancelRequested(false);
    setRecoveryReview(null);
    void load(controller.signal);
    return () => controller.abort();
  }, [load, kind, runId]);

  const state = detail?.observed.state;
  useEffect(() => {
    if (!detail || !state || TERMINAL.includes(state)) return;
    const timer = setInterval(() => {
      if (document.visibilityState === 'visible') void load(undefined, true);
    }, pollMs);
    return () => clearInterval(timer);
  }, [detail, state, pollMs, load]);

  // Staleness only needs to be re-checked at the poll cadence, not every second.
  useEffect(() => {
    const timer = setInterval(() => setStaleNow(Date.now()), pollMs);
    return () => clearInterval(timer);
  }, [pollMs]);

  useEffect(() => {
    if (!refreshKey) return;
    const controller = new AbortController();
    void load(controller.signal, hasDetail.current);
    return () => controller.abort();
  }, [refreshKey, load]);

  const loadAttempts = useCallback(
    async (path: string, append: boolean, signal?: AbortSignal) => {
      setAttemptsLoading(true);
      try {
        const page: ApiPage<Attempt> = await apiPage<Attempt>(path, token, signal);
        if (signal?.aborted) return;
        if (append) {
          setAttempts((current) => [...current, ...page.results]);
        } else {
          setAttempts((current) => {
            const seen = new Set<string>();
            return [...page.results, ...current].filter((row) => {
              if (seen.has(row.attempt_id)) return false;
              seen.add(row.attempt_id);
              return true;
            });
          });
        }
        if (append || !attemptsInitialized.current) setAttemptsNext(page.next || null);
        attemptsInitialized.current = true;
        setAttemptsError(null);
      } catch (failure) {
        if (!signal?.aborted) setAttemptsError(errorMessage(failure));
      } finally {
        if (!signal?.aborted) setAttemptsLoading(false);
      }
    },
    [token]
  );

  const attemptFingerprint = `${detail?.observed.updated_at ?? ''}|${detail?.observed.attempts ?? ''}`;

  useEffect(() => {
    if (!detail?.links.job) return;
    const controller = new AbortController();
    void loadAttempts(attemptsPath(kind, runId), false, controller.signal);
    return () => controller.abort();
    // attemptFingerprint changes only when the recorded run actually moved.
  }, [kind, runId, attemptFingerprint, loadAttempts]);

  async function requestCancellation() {
    const endpoint = detail?.actions.cancel.endpoint;
    if (!detail || !endpoint || busy) return;
    setBusy(true);
    setActionError(null);
    try {
      await apiRequest(endpoint, token, { method: 'POST', body: '{}' });
      setCancelRequested(true);
      await load(undefined, true);
      if (detail?.links.job) await loadAttempts(attemptsPath(kind, runId), false);
    } catch (failure) {
      setActionError(errorMessage(failure));
    } finally {
      setBusy(false);
    }
  }

  async function reviewRecovery() {
    if (!detail?.actions.resume.endpoint) return;
    setBusy(true); setActionError(null);
    try { setRecoveryReview(await apiRequest(detail.actions.resume.endpoint, token)); }
    catch (e) { setActionError(errorMessage(e)); } finally { setBusy(false); }
  }
  async function resumeRecovery() {
    if (!recoveryReview || !detail?.actions.resume.endpoint) return;
    setBusy(true); setActionError(null);
    try {
      const child = await apiRequest<{ run_id: string }>(detail.actions.resume.endpoint, token, { method: 'POST', body: JSON.stringify({ checkpoint_id: recoveryReview.checkpoint_id, budget_policy_id: recoveryReview.policy_id }) });
      window.location.hash = runHash('training', child.run_id);
    } catch (e) { setActionError(errorMessage(e)); setRecoveryReview(null); await load(undefined, true); }
    finally { setBusy(false); }
  }
  async function loadHistory() {
    setBusy(true); setHistoryError('');
    try { const record = await apiRequest<{ metrics_log: Record<string, unknown>[] }>(`/api/v1/training-runs/${runId}/`, token); setFullMetrics(record.metrics_log); }
    catch (e) { setHistoryError(errorMessage(e)); } finally { setBusy(false); }
  }

  const cancel = detail?.actions.cancel;
  const resume = detail?.actions.resume;
  const requested = cancelRequested || Boolean(cancel?.requested);
  const acknowledged = Boolean(cancel?.acknowledged) || detail?.observed.state === 'cancelled';
  const live = Boolean(detail) && !TERMINAL.includes(state ?? '');
  const stale = updatedAt !== null && staleNow - updatedAt > pollMs * 2;
  const links = detail?.links ?? {};
  const displayName = detail?.name?.replace(/^(Training run|Evaluation) [a-f0-9]{8}$/i, t(KIND_LABEL[kind]));
  const blockers = [...(cancel?.blocked_by ?? []), ...(resume?.blocked_by ?? [])].slice(0, 3);
  const desiredAction = detail?.desired.action
    ? `${statusLabel(detail.desired.action)} · ${acknowledged ? t('run.acknowledged') : requested ? t('run.requestedPending') : detail.desired.acknowledged ? t('run.acknowledged') : t('run.pending')}`
    : t('common.none');
  const freshnessTone = connectionError ? 'error' : live && stale ? 'caution' : undefined;

  const properties = detail && (
    <aside className="runs-properties" aria-labelledby="run-properties-title">
      <h2 id="run-properties-title">{t('run.properties')}</h2>
      <KeyValueList className="runs-properties-list" items={[
        { key: 'observed', label: t('run.observed'), value: <span className="runs-property-status"><StatusBadge status={detail.observed.state} />{detail.observed.job_state && detail.observed.job_state !== detail.observed.state && <small>{t('run.jobState', { state: statusLabel(detail.observed.job_state) })}</small>}</span> },
        { key: 'desired', label: t('run.desired'), value: desiredAction },
        { key: 'progress', label: t('train.col.progress'), value: detail.observed.current_step === null ? t('run.notTracked') : `${detail.observed.current_step} / ${detail.observed.total_steps}` },
        { key: 'attempts', label: t('run.attempts'), value: detail.observed.attempts ?? t('run.noJob') },
        { key: 'worker', label: t('run.worker'), value: `${detail.ownership.worker ?? t('run.notAssigned')} · ${statusLabel(detail.ownership.state)}` },
        { key: 'lease', label: t('run.lease'), value: detail.ownership.lease_expires_at ? new Date(detail.ownership.lease_expires_at).toLocaleString() : t('run.noLease') },
        { key: 'mode', label: t('run.executionMode'), value: detail.execution_mode },
        { key: 'evidence', label: t('train.details.evidence'), value: detail.evidence ? `${detail.evidence.level} · ${detail.evidence.source}` : t('run.noEvidence') },
        { key: 'updated', label: t('run.updated'), value: new Date(detail.observed.updated_at).toLocaleString() },
        { key: 'id', label: t('train.details.runId'), value: <Identifier value={runId} label={t('train.details.runId')} display="code" /> },
      ]} />
      {detail.ownership.reason && <p className="runs-hint">{detail.ownership.reason}</p>}
    </aside>
  );

  return (
    <div className="runs-page">
      <ResourceState loading={loading && !detail} error={error} onRetry={() => void load()} />
      {detail && (
        <>
          <header className="runs-states">
            <div className="runs-head-main">
              <h2>{displayName ?? t('run.detail')}</h2>
              <div data-ui="actions">
                <StatusBadge status={detail.observed.state} />
                <span className="muted">{t(KIND_LABEL[kind])}</span>
                {requested && <StatusBadge status="cancellation_requested" label={acknowledged ? t('run.cancelAcknowledged') : t('run.cancelRequested')} />}
              </div>
              {detail.observed.current_step !== null && (live || detail.observed.current_step < (detail.observed.total_steps ?? 0)) && (
                <div className="runs-progress">
                  <span>{t('train.col.progress')}</span>
                  <strong>{detail.observed.current_step} / {detail.observed.total_steps}</strong>
                  <progress value={detail.observed.current_step} max={detail.observed.total_steps || 1} aria-label={t('run.progress')} />
                </div>
              )}
              <p className="runs-freshness" role="status" aria-live="polite" data-tone={freshnessTone}>
                {connectionError
                  ? t('run.interrupted', { error: connectionError })
                  : live
                  ? <><RelativeTime from={updatedAt} prefix={t('run.lastUpdate')} /> · {t('run.polling', { seconds: Math.round(pollMs / 1000) })}{stale ? ` · ${t('run.stale')}` : ''}</>
                  : detail.observed.completed_at
                  ? <>{t(detail.observed.state === 'completed' || detail.observed.state === 'succeeded' ? 'run.finished' : 'run.ended')} <When value={detail.observed.completed_at} /></>
                  : <>{t('run.finalState')} · <RelativeTime from={updatedAt} prefix={t('run.lastUpdate')} /></>}
              </p>
            </div>
            <div data-ui="actions">
              {(cancel?.available || requested) && (
                <Button type="button" variant="primary" disabled={!cancel?.available || busy || requested} onClick={() => void requestCancellation()}>
                  {acknowledged ? t('run.cancelAcknowledged') : requested ? t('run.cancelRequested') : t('train.cancelRun')}
                </Button>
              )}
              {resume?.available && <Button type="button" variant={cancel?.available ? 'secondary' : 'primary'} disabled={busy || stale || !!connectionError} onClick={() => void reviewRecovery()}>{t('run.reviewRecovery')}</Button>}
              {resume?.recovery_run_id && <LinkButton href={runHash('training', resume.recovery_run_id)}>{t('run.openRecovery')}</LinkButton>}
              {live && <Button type="button" variant="quiet" onClick={() => void load()}><RefreshCw size={16} aria-hidden="true" />{t('run.refresh')}</Button>}
              <LinkButton variant="secondary" href={sourceHash(window.location.hash, BACK[kind].hash)}><ArrowLeft size={16} aria-hidden="true" className="runs-back-icon" />{t(BACK[kind].label)}</LinkButton>
            </div>
          </header>

          <div className="runs-layout">
          {properties}
          <div className="runs-main">
          {actionError && <Notice tone="error" role="alert">{actionError}</Notice>}
          {blockers.length > 0 && detail.observed.state !== 'completed' && <ul className="runs-blockers">{blockers.map((reason) => <li key={reason}>{reason}</li>)}</ul>}

          {recoveryReview && (
            <div className="runs-review" aria-label={t('run.recoveryReview')}>
              <h3>{t('run.resumeFrom', { step: recoveryReview.step })}</h3>
              <p>{t('run.reserveRemaining', { steps: recoveryReview.remaining_steps })}</p>
              <p>{recoveryReview.replay_limits}</p>
              <DataInspector value={recoveryReview.pins} />
              {recoveryReview.blocked_by.map(reason => <p key={reason} role="alert">{reason}</p>)}
              <div data-ui="actions">
                <Button type="button" variant="primary" disabled={busy || !recoveryReview.available} onClick={() => void resumeRecovery()}>{t('run.resume')}</Button>
                <Button type="button" disabled={busy} onClick={() => setRecoveryReview(null)}>{t('run.closeRecovery')}</Button>
              </div>
            </div>
          )}

          {kind === 'training' && detail.report && <TrainingReport detail={detail} report={detail.report} />}

          {kind === 'training' && detail.observed.state === 'completed' && detail.report?.output_model && <ModelPassport runId={detail.id} token={token} />}

          <Section title={t('run.records')} description={t('run.recordsHint')} className="runs-records">
          <DisclosureGroup>
          {Boolean(detail.links.job) && (
            <Disclosure summary={t(attemptsNext ? 'run.attemptsLoaded' : 'run.attemptsCount', { count: attempts.length })} variant="card">
              <ResourceState error={attemptsError} onRetry={() => void loadAttempts(attemptsPath(kind, runId), false)} />
              {attempts.length === 0 && !attemptsLoading && <p className="muted">{t('run.noAttempts')}</p>}
              {attempts.length > 0 && (
                <div className="table-scroll" tabIndex={0}>
                  <RecordTable>
                    <thead><tr><th scope="col">{t('run.attempt')}</th><th scope="col">{t('train.col.status')}</th><th scope="col">{t('run.worker')}</th><th scope="col">{t('train.col.progress')}</th><th scope="col">{t('run.started')}</th><th scope="col">{t('run.outcome')}</th></tr></thead>
                    <tbody>
                      {attempts.map((attempt, index) => (
                        <tr key={attempt.attempt_id}>
                          <td>{t('run.attemptNumber', { number: index + 1 })}<small>{attempt.lease_expires_at ? t('run.leaseUntil', { time: new Date(attempt.lease_expires_at).toLocaleTimeString() }) : t('run.noLeaseShort')}</small></td>
                          <td><StatusBadge status={attempt.status} /></td>
                          <td>{attempt.worker ?? t('run.unassigned')}{attempt.worker_status && <small>{attempt.worker_status}</small>}</td>
                          <td>{Math.round((attempt.progress ?? 0) * 100)}%</td>
                          <td><When value={attempt.started_at} /></td>
                          <td>{attempt.error || (attempt.has_result ? t('run.resultRecorded') : t('run.noOutcome'))}</td>
                        </tr>
                      ))}
                    </tbody>
                  </RecordTable>
                </div>
              )}
              {attemptsNext && (
                <div data-ui="actions"><Button type="button" disabled={attemptsLoading} onClick={() => void loadAttempts(nextPagePath(attemptsNext, attemptsPath(kind, runId)), true)}>
                  {attemptsLoading ? t('run.loading') : t('run.loadMore')}
                </Button></div>
              )}
              <p className="runs-hint">{t('run.appendOnly')}</p>
            </Disclosure>
          )}

          {detail.checkpoints && <RunCheckpoints checkpoints={detail.checkpoints} />}

          <RunMetrics kind={kind} detail={detail} open={kind === 'training' && !detail.report} busy={busy} fullMetrics={fullMetrics} historyError={historyError} onLoadHistory={() => void loadHistory()} />

          <Disclosure summary={t('run.evidenceUsage')} variant="card">
            <div className="runs-columns">
              <div>
                <h3>{t('run.executionRecord')}</h3>
                <EventTimeline events={[
                  { label: t('run.created'), detail: new Date(detail.observed.created_at).toLocaleString() },
                  ...(detail.observed.started_at ? [{ label: t('run.executionStarted'), detail: new Date(detail.observed.started_at).toLocaleString() }] : []),
                  { label: t('run.currentState'), status: detail.observed.state, detail: new Date(detail.observed.updated_at).toLocaleString() },
                  ...(detail.observed.completed_at ? [{ label: t('run.executionEnded'), detail: new Date(detail.observed.completed_at).toLocaleString() }] : []),
                ]} />
                <h3>{t('run.recordedEvidence')}</h3>
                {detail.evidence ? <KeyValueList items={[
                  { label: t('run.level'), value: detail.evidence.level },
                  { label: t('run.source'), value: detail.evidence.source },
                  { label: t('run.projection'), value: new Date(detail.generated_at).toLocaleString() },
                ]} /> : <p className="muted">{t('run.noJobEvidence')}</p>}
              </div>
              <div>
                <h3>{t('run.reservation')}</h3>
                {detail.usage.reservations.length === 0 ? <p className="muted">{t('run.noReservation')}</p> : <ul className="runs-list">
                  {detail.usage.reservations.map((item) => <li key={item.reservation_id}>{item.policy_name}: {statusLabel(item.state)} · {t('run.estimated', { amount: item.estimated_amount, unit: item.unit })}{item.settled_amount ? ` · ${t('run.settled', { amount: item.settled_amount })}` : ''}</li>)}
                </ul>}
                <h3>{t('run.usageEvents')}</h3>
                {detail.usage.events.length === 0 ? <p className="muted">{t('run.noUsage')}</p> : <>
                  <ul className="runs-list">{detail.usage.events.map((event) => <li key={event.usage_id}>{new Date(event.occurred_at).toLocaleString()} · {event.quantity} {event.unit}</li>)}</ul>
                  {detail.usage.events_truncated && <p className="runs-hint">{t('run.usageTruncated')}</p>}
                </>}
                {resume?.budget && <p className="runs-hint">{t('train.form.budget')} ({resume.budget.state}): {resume.budget.reason}</p>}
                {resume?.checkpoint && <p className="runs-hint">{t('run.checkpoint')}: {resume.checkpoint.reason}{resume.checkpoint.step === null ? '' : ` (${t('train.details.step', { step: resume.checkpoint.step })})`}</p>}
                {resume?.operator_path && <p className="runs-hint">{resume.operator_path}</p>}
                {resume?.preserves_history && <p className="runs-hint">{resume.preserves_history}</p>}
              </div>
            </div>
            <h3>{t('run.pinnedInputs')}</h3>
            <DataInspector value={detail.inputs} />
          </Disclosure>

          <RunLinks links={links} />

          <Disclosure summary={t('run.note')} variant="card">
            <DraftIndicator draft={noteDraft} />
            <MultilineControl id="run-recovery-note" label={t('run.noteLabel')} hint={t('run.noteHint')} value={note} onChange={(event) => setNote(event.target.value)} placeholder={t('run.notePlaceholder')} />
            <p className="runs-hint" aria-live="polite">{note ? t('run.noteKept', { count: note.length }) : t('run.noDraft')}</p>
          </Disclosure>
          </DisclosureGroup>
          </Section>
          </div>
          </div>
        </>
      )}
    </div>
  );
}
