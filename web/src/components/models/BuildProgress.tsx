import { useEffect, useState, type ReactNode } from 'react';
import { Check, CircleDashed, CircleSlash, LoaderCircle, Rocket, TriangleAlert, UserRound, X } from 'lucide-react';
import { Badge, Button, Disclosure, Notice, StatusBadge } from '../ui';
import { errorMessage } from '../../api/client';
import {
  approveBuild, buildProgress, buildTimes, cancelBuild, elapsedMinutes, isActive, readBuild, resumeBuild, deployBuildAnyway,
  type BuildCase, type BuildDetail, type BuildStepState, type BuildVerdict,
} from '../../api/model-builds';
import { BUILDS_CHANGED, markStopSeen } from '../../api/build-notices';
import { formatDuration } from '../../api/first-run';
import { t, type MessageKey } from '../../i18n';
import { BlindTestAuthor, BlindTestOutcome, BlindTestScores } from './BlindTestScores';
import './build-progress.css';

const POLL_MS = 4000;
const ICONS: Record<BuildStepState, ReactNode> = {
  done: <Check size={14} />, skipped: <CircleSlash size={14} />, failed: <TriangleAlert size={14} />,
  running: <LoaderCircle size={14} className="build-spin" />, waiting: <UserRound size={14} />, pending: <CircleDashed size={14} />,
};

/** One model build: live steps, the approval of its blind test, and the scorecard when it finishes. */
export function BuildProgress({ token, buildId, initial, onClose }: { token: string; buildId: string; initial?: BuildDetail | null; onClose?(): void }) {
  const [build, setBuild] = useState<BuildDetail | null>(initial ?? null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const active = !build || isActive(build.status);

  useEffect(() => {
    if (!active) return;
    const controller = new AbortController();
    let timer = 0;
    const load = async () => {
      try { const next = await readBuild(token, buildId, controller.signal); setBuild(next); setError(''); if (!isActive(next.status)) return; }
      catch (e) { if (!controller.signal.aborted) setError(errorMessage(e)); }
      if (!controller.signal.aborted) timer = window.setTimeout(load, POLL_MS);
    };
    void load();
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [token, buildId, active]);

  // The browser tab counts builds that need someone; a stop counts as seen once it was on a screen someone could look at.
  const { status, finished_at: finishedAt } = build ?? {};
  useEffect(() => {
    if (!status) return;
    const looked = () => {
      if (document.hidden) return;
      if (status === 'failed') markStopSeen({ build_id: buildId, finished_at: finishedAt ?? null });
      window.dispatchEvent(new Event(BUILDS_CHANGED));
    };
    looked();
    document.addEventListener('visibilitychange', looked);
    return () => document.removeEventListener('visibilitychange', looked);
  }, [buildId, status, finishedAt]);

  async function act(action: (token: string, id: string) => Promise<BuildDetail>) {
    setBusy(true); setError('');
    try { setBuild(await action(token, buildId)); } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }

  if (!build) return <section className="build-progress" aria-busy="true"><p role="status" className="muted">{error || t('build.loading')}</p></section>;
  const progress = buildProgress(build.steps);
  const times = buildTimes(build);
  // Builds from before working time was counted only know when they started and ended.
  const minutes = times ? null : elapsedMinutes(build.started_at || build.created_at, build.finished_at);
  const evaluation = build.result?.evaluation;
  const preview = build.result?.preview, speed = build.result?.speed;
  const waiting = build.status === 'waiting' && build.step === 'approve';

  return <section className="build-progress" aria-labelledby={`build-${build.build_id}`} aria-busy={active}>
    <header className="build-head">
      <div>
        <h3 id={`build-${build.build_id}`}><span className="mono">{build.name}</span></h3>
        <p className="muted">{[t('build.progress', { done: progress.done, total: progress.total }),
          times ? t('build.worked', { time: formatDuration(times.worked) }) : '',
          times?.waited ? t('build.waited', { time: formatDuration(times.waited) }) : '',
          minutes ? t(active ? 'build.elapsed' : 'build.took', { minutes }) : '',
          build.written ? t('build.kept', { kept: build.kept, written: build.written }) : ''].filter(Boolean).join(' · ')}</p>
      </div>
      <div className="build-head-actions">
        <StatusBadge status={build.status} tone={build.status === 'waiting' ? 'caution' : undefined} label={t(`build.status.${build.status}` as MessageKey)} />
        {active && <Button type="button" size="sm" variant="quiet" disabled={busy} onClick={() => void act(cancelBuild)}>{t('build.cancel')}</Button>}
        {!active && onClose && <Button type="button" size="sm" variant="quiet" onClick={onClose} aria-label={t('common.close')}><X size={16} aria-hidden="true" /></Button>}
      </div>
    </header>
    <progress max={progress.total} value={progress.done} aria-label={t('build.progress', { done: progress.done, total: progress.total })} />
    {error && build.status !== 'completed' && <Notice tone="error" role="alert">{error}</Notice>}
    {active && build.stalled && <Notice tone="caution" role="status">{t('build.stalled')}</Notice>}
    {active && build.result?.start_warnings?.map(warning => <Notice key={warning} tone="caution">{warning}</Notice>)}
    {active && !build.stalled && build.awake && <p className="build-awake muted" data-awake={build.awake}>{t(`build.awake.${build.awake}` as MessageKey)}</p>}
    {build.status === 'failed' && build.error && <Notice tone="error">{build.error}</Notice>}
    {build.status === 'failed' && <div data-ui="actions"><Button type="button" variant="primary" disabled={busy} onClick={() => void act(resumeBuild)}>{t('build.resume')}</Button>
      <span className="muted">{t('build.resumeHint')}</span></div>}
    <ol className="build-steps">
      {build.steps.map(step => <li key={step.id} data-state={step.state}>
        <span className="build-step-icon" aria-hidden="true">{ICONS[step.state]}</span>
        <div><span className="build-step-title">{step.title}</span><span className="visually-hidden">: {t(`build.state.${step.state}` as MessageKey)}</span>
          {step.note && <p>{step.note}</p>}</div>
      </li>)}
    </ol>
    {waiting && <section className="build-approve" aria-labelledby={`approve-${build.build_id}`}>
      <h4 id={`approve-${build.build_id}`}>{t('build.approveTitle')}</h4>
      <p className="muted">{t('build.approveIntro')}</p>
      <CaseTable cases={build.test_cases.slice(0, 10)} />
      <div data-ui="actions"><Button type="button" variant="primary" disabled={busy} onClick={() => void act(approveBuild)}><Check size={16} aria-hidden="true" />{t('build.approve')}</Button></div>
    </section>}
    {evaluation && <section className="build-scorecard" aria-labelledby={`score-${build.build_id}`} data-verdict={evaluation.outcome}>
      <h4 id={`score-${build.build_id}`}>{t('build.scorecard')}</h4>
      <BlindTestOutcome outcome={evaluation.outcome} next />
      <BlindTestScores cases={evaluation.cases} model={{ passed: evaluation.trained_passed, score: evaluation.trained_score, range: evaluation.trained_range ?? null }}
        base={{ passed: evaluation.base_passed, score: evaluation.base_score, range: evaluation.base_range ?? null }} />
      <BlindTestAuthor author={evaluation.test_author ?? 'unknown'} counts={evaluation.test_authors} />
      <Disclosure summary={t('build.how')} variant="quiet"><ul className="build-how">
        <li>{t('build.how.blind', { cases: evaluation.cases })}</li>
        <li>{t('build.how.instructions')}</li>
        <li>{t('build.how.pairs', { wins: evaluation.wins, losses: evaluation.losses })}</li>
        <li>{t('build.how.range')}</li>
        <li>{t('build.how.limits')}</li>
      </ul></Disclosure>
      {build.result.deployment ? <Notice tone="success" className="build-deployed"><Rocket size={16} aria-hidden="true" /><span>{t('build.deployed', { name: build.result.deployment })}
        {build.result.used_anyway && build.result.used_anyway !== 'better' && <> {t('build.usedAnyway', { outcome: t(`build.verdict.${build.result.used_anyway}` as MessageKey) })}</>}</span></Notice>
        : build.status === 'completed' && <UseAnyway name={build.name} outcome={evaluation.outcome} busy={busy} error={error} onUse={() => void act((key, id) => deployBuildAnyway(key, id, evaluation.outcome))} />}
      {!!build.result.cases?.length && <CaseTable cases={build.result.cases} answers />}
    </section>}
    {preview && <section className="build-scorecard" aria-labelledby={`preview-${build.build_id}`}>
      <h4 id={`preview-${build.build_id}`}>{t('build.previewTitle')}</h4>
      <Notice tone="info" as="p">{t(`build.previewReason.${build.spec.task}` as MessageKey)}</Notice>
      <CaseTable cases={build.result.cases || []} answers unscored />
    </section>}
    {speed && <p className="build-speed"><strong>{t('build.speed', { ms: speed.median_ms })}</strong>{' '}
      <span className="muted">{t('build.speedDetail', { requested: speed.requested_ms, answers: speed.answers, computer: speed.computer })}</span></p>}
  </section>;
}

/** A build that did not go live by itself: why, and a way to use it that names the outcome before anything happens. */
function UseAnyway({ name, outcome, busy, error, onUse }: { name: string; outcome: BuildVerdict; busy: boolean; error: string; onUse(): void }) {
  const [asking, setAsking] = useState(false);
  const proven = outcome === 'better';
  return <div className="build-anyway">
    <p>{t(`build.held.${outcome}` as MessageKey)}</p>
    {!asking ? <Button type="button" disabled={busy} onClick={() => setAsking(true)}>{t(proven ? 'build.use' : 'build.useAnyway')}</Button>
      : <div className="build-anyway-ask" role="group" aria-label={t(proven ? 'build.use' : 'build.useAnyway')}>
        <p role="status"><strong>{t('build.useOutcome', { outcome: t(`build.verdict.${outcome}` as MessageKey) })}</strong> {t('build.useConfirm', { name })}</p>
        <div data-ui="actions"><Button type="button" variant="primary" autoFocus disabled={busy} onClick={onUse}><Rocket size={16} aria-hidden="true" />{t(proven ? 'build.use' : 'build.useAnyway')}</Button>
          <Button type="button" variant="quiet" disabled={busy} onClick={() => setAsking(false)}>{t('common.cancel')}</Button></div>
        {error && <Notice tone="error" role="alert">{error}</Notice>}
      </div>}
  </div>;
}

/** ``unscored`` shows the answers without Pass or Miss, for jobs a score would mislead on. */
function CaseTable({ cases, answers, unscored }: { cases: BuildCase[]; answers?: boolean; unscored?: boolean }) {
  return <div className="build-cases" role="region" aria-label={t('build.casesTitle')} tabIndex={0}>
    <table>
      <thead><tr><th scope="col">{t('build.input')}</th><th scope="col">{t('build.expected')}</th>
        {answers && <><th scope="col">{t('build.base')}</th><th scope="col">{t('build.trained')}</th></>}</tr></thead>
      <tbody>{cases.map((item, index) => <tr key={index}>
        <td dir="auto">{item.input}</td><td dir="auto" className="mono">{item.expected}</td>
        {answers && <><td dir="auto">{unscored ? item.base_answer : <Answer text={item.base_answer} passed={item.base_passed} />}</td>
          <td dir="auto">{unscored ? item.trained_answer : <Answer text={item.trained_answer} passed={item.trained_passed} />}</td></>}
      </tr>)}</tbody>
    </table>
  </div>;
}

function Answer({ text, passed }: { text?: string; passed?: boolean }) {
  return <span className="build-answer"><Badge tone={passed ? 'success' : 'error'}>{passed ? t('build.pass') : t('build.fail')}</Badge><span>{text}</span></span>;
}
