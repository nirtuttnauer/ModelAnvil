import { useEffect, useState, type ReactNode } from 'react';
import { Check, CircleDashed, CircleSlash, LoaderCircle, Rocket, TriangleAlert, UserRound, X } from 'lucide-react';
import { Badge, Button, Notice, StatusBadge } from '../ui';
import { errorMessage } from '../../api/client';
import {
  approveBuild, buildProgress, cancelBuild, elapsedMinutes, isActive, percent, readBuild, resumeBuild,
  type BuildCase, type BuildDetail, type BuildStepState,
} from '../../api/model-builds';
import { t, type MessageKey } from '../../i18n';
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

  async function act(action: typeof approveBuild) {
    setBusy(true); setError('');
    try { setBuild(await action(token, buildId)); } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }

  if (!build) return <section className="build-progress" aria-busy="true"><p role="status" className="muted">{error || t('build.loading')}</p></section>;
  const progress = buildProgress(build.steps);
  const minutes = elapsedMinutes(build.started_at || build.created_at, build.finished_at);
  const evaluation = build.result?.evaluation;
  const preview = build.result?.preview, speed = build.result?.speed;
  const waiting = build.status === 'waiting' && build.step === 'approve';

  return <section className="build-progress" aria-labelledby={`build-${build.build_id}`} aria-busy={active}>
    <header className="build-head">
      <div>
        <h3 id={`build-${build.build_id}`}><span className="mono">{build.name}</span></h3>
        <p className="muted">{[t('build.progress', { done: progress.done, total: progress.total }),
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
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {active && build.stalled && <Notice tone="caution" role="status">{t('build.stalled')}</Notice>}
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
      <div className="build-verdict">
        <strong>{t(`build.verdict.${evaluation.outcome}` as MessageKey)}</strong>
        <p>{t('build.verdictBody', { trained: evaluation.trained_passed, base: evaluation.base_passed, cases: evaluation.cases })}</p>
      </div>
      <dl className="build-scores">
        <div><dt>{t('build.trained')}</dt><dd>{percent(evaluation.trained_score)}</dd></div>
        <div><dt>{t('build.base')}</dt><dd>{percent(evaluation.base_score)}</dd></div>
        <div><dt>{t('build.casesHeld')}</dt><dd>{evaluation.cases}</dd></div>
      </dl>
      {build.result.deployment ? <Notice tone="success" className="build-deployed"><Rocket size={16} aria-hidden="true" /><span>{t('build.deployed', { name: build.result.deployment })}</span></Notice>
        : <p className="muted">{build.steps.find(step => step.id === 'deploy')?.note}</p>}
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
