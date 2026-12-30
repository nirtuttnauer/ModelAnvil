import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import { Check, CircleDashed, CircleSlash, LoaderCircle, Rocket, TriangleAlert, UserRound } from 'lucide-react';
import { Badge, Button, Disclosure, Notice, StatusBadge } from '../ui';
import { errorMessage } from '../../api/client';
import {
  approveBuild, checkedCases, isNext, buildProgress, buildTimes, cancelBuild, elapsedMinutes, isActive, readBuild, resumeBuild, deployBuildAnyway,
  type BuildCase, type BuildDetail, type BuildStepState, type BuildEvaluation,
} from '../../api/model-builds';
import { buildWords } from '../../api/build-words';
import { BUILDS_CHANGED, markStopSeen } from '../../api/build-notices';
import { formatDuration } from '../../api/first-run';
import { getLocale, t, type MessageKey } from '../../i18n';
import { useCanReview, useReviewOnly } from '../access/Access';
import { BlindTestReview } from './BlindTestReview';
import { BlindTestAuthor, BlindTestOutcome, BlindTestScores } from './BlindTestScores';
import { DeleteBuild } from './DeleteBuild';
import { comparedWith, LearnedFixes, VersionDecision, VersionScores } from './VersionOutcome';
import { SentOutside } from './SentOutside';
import { RowCounts } from './OwnExamples';
import './build-progress.css';
import { madeName } from '../../api/made-names';

const POLL_MS = 4000;
const ICONS: Record<BuildStepState, ReactNode> = {
  done: <Check size={14} />, skipped: <CircleSlash size={14} />, failed: <TriangleAlert size={14} />,
  running: <LoaderCircle size={14} className="build-spin" />, waiting: <UserRound size={14} />, pending: <CircleDashed size={14} />,
};

function teacherWords(choice: BuildDetail['teacher_choice']) {
  if (choice?.where === 'outside') return t('build.choice.was.outside', { model: choice.name, provider: choice.provider ?? '' });
  if (choice?.where === 'nobody') return t('build.choice.was.nobody');
  return t(choice?.where === 'this_computer' ? 'build.choice.was.this_computer' : 'build.choice.was.not_recorded');
}

/** One version of a model: the approval of its blind test while it waits, its steps while it is built, and its results when it finishes. */
export function BuildProgress({ token, buildId, initial, title, appName, live, toChoice, onChange, onDeleted }: {
  token: string; buildId: string; initial?: BuildDetail | null;
  /** The heading, instead of the build's own name. */ title?: string;
  /** The name apps call, when it is not the build's own name. */ appName?: string;
  /** Whether apps get this version now. Without it the build's own record of going live is all that is shown. */ live?: boolean;
  /** Goes up each time the reader asks for the choice about this version. */ toChoice?: number;
  /** Called when the build moves to another status or step, or a person changed it here. */ onChange?(build: BuildDetail): void;
  /** Where to go once the build was deleted. */ onDeleted?(): void;
}) {
  const [build, setBuild] = useState<BuildDetail | null>(initial ?? null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [unsaved, setUnsaved] = useState(false);
  /** Reviewers check and approve the test; starting, stopping and serving a build needs the engineer role. */
  const reviewOnly = useReviewOnly(), canReview = useCanReview();
  /** When the build was last changed from here. A poll that started earlier would show the older test. */
  const changedAt = useRef(0);
  const active = !build || isActive(build.status);

  useEffect(() => {
    if (!active) return;
    const controller = new AbortController();
    let timer = 0;
    const load = async () => {
      const asked = performance.now();
      try { const next = await readBuild(token, buildId, controller.signal); if (asked >= changedAt.current) setBuild(next); setError(''); if (!isActive(next.status)) return; }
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

  const tell = useRef(onChange); tell.current = onChange;
  const known = useRef('');
  useEffect(() => {
    if (!build) return;
    // A choice about a next version changes the page around it too, also when the status stays the same.
    const now = JSON.stringify([build.status, build.step, build.deployment, build.decision?.live, build.decision?.kept, build.result?.used?.at]);
    if (known.current && known.current !== now) tell.current?.(build);
    known.current = now;
  }, [build]);

  async function act(action: (token: string, id: string) => Promise<BuildDetail>) {
    setBusy(true); setError('');
    try { changed(await action(token, buildId)); } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }

  const changed = useCallback((next: BuildDetail) => { changedAt.current = performance.now(); setBuild(next); }, []);

  if (!build) return <section className="build-progress" aria-busy="true"><p role="status" className="muted">{error || t('build.loading')}</p></section>;
  const progress = buildProgress(build.steps);
  const times = buildTimes(build);
  // Builds from before working time was counted only know when they started and ended.
  const minutes = times ? null : elapsedMinutes(build.started_at || build.created_at, build.finished_at);
  const evaluation = build.result?.evaluation;
  const next = !!evaluation && isNext(evaluation);
  const preview = build.result?.preview, speed = build.result?.speed;
  const usedAnyway = build.result?.used_anyway !== 'better' ? build.result?.used_anyway : null;
  const waiting = build.status === 'waiting' && build.step === 'approve';

  const made = <>
    <p className="build-teacher muted">{teacherWords(build.teacher_choice)}</p>
    <ol className="build-steps">
      {build.steps.map(step => <li key={step.id} data-state={step.state}>
        <span className="build-step-icon" aria-hidden="true">{ICONS[step.state]}</span>
        <div><span className="build-step-title">{buildWords(step.title)}</span><span className="visually-hidden">: {t(`build.state.${step.state}` as MessageKey)}</span>
          {step.note && <p>{buildWords(step.note)}</p>}</div>
      </li>)}
    </ol>
  </>;

  return <section className="build-progress" aria-labelledby={`build-${build.build_id}`} aria-busy={active}>
    <header className="build-head">
      <div>
        <h3 id={`build-${build.build_id}`} tabIndex={-1}>{title ?? <span className="mono">{build.name}</span>}</h3>
        <p className="muted">{[t('build.progress', { done: progress.done, total: progress.total }),
          times ? t('build.worked', { time: formatDuration(times.worked) }) : '',
          times?.waited ? t('build.waited', { time: formatDuration(times.waited) }) : '',
          minutes ? t(active ? 'build.elapsed' : 'build.took', { minutes }) : '',
          build.written ? t('build.kept', { kept: build.kept, written: build.written }) : ''].filter(Boolean).join(' · ')}</p>
      </div>
      <div className="build-head-actions">
        <StatusBadge status={build.status} tone={build.status === 'waiting' ? 'caution' : undefined} label={t(build.status === 'waiting' && !canReview ? 'build.waitsForApproval' : `build.status.${build.status}` as MessageKey)} />
        {active && !reviewOnly && <Button type="button" size="sm" variant="quiet" disabled={busy} onClick={() => void act(cancelBuild)}>{t('build.cancel')}</Button>}
      </div>
    </header>
    {/* What needs a person comes before the steps that led to it. */}
    {waiting && !canReview && <section className="build-approve" aria-labelledby={`approve-${build.build_id}`}>
      <h4 id={`approve-${build.build_id}`}>{t('build.casesTitle')}</h4>
      <p className="muted">{t('build.testWaits')}</p>
      <CaseTable cases={build.test_cases} />
    </section>}
    {waiting && canReview && <section className="build-approve" aria-labelledby={`approve-${build.build_id}`}>
      <h4 id={`approve-${build.build_id}`}>{t('build.approveTitle')}</h4>
      <p className="muted">{t('build.approveIntro')}</p>
      <BlindTestReview token={token} build={build} onChange={changed} onUnsaved={setUnsaved} />
      {mostlyUnchecked(build.test_cases) && <Notice tone="caution" as="p">{t('blind.unchecked', { checked: checkedCases(build.test_cases), total: build.test_cases.length })}</Notice>}
      <div data-ui="actions"><Button type="button" variant="primary" disabled={busy || unsaved || !build.test_cases.length} onClick={() => void act(approveBuild)}><Check size={16} aria-hidden="true" />{t('build.approve')}</Button>
        {unsaved && <span role="status">{t('blind.finishFirst')}</span>}</div>
    </section>}
    {build.status !== 'completed' && <progress max={progress.total} value={progress.done} aria-label={t('build.progress', { done: progress.done, total: progress.total })} />}
    {error && build.status !== 'completed' && <Notice tone="error" role="alert">{error}</Notice>}
    {active && build.test_ready_at && build.review === 'me' && !build.stalled && <Notice tone="info" as="p">{t('build.testReadyAt', { time: new Date(build.test_ready_at).toLocaleTimeString(getLocale(), { hour: 'numeric', minute: '2-digit' }) })}</Notice>}
    {active && build.stalled && <Notice tone="caution" role="status">{t('build.stalled')}</Notice>}
    {active && build.result?.start_warnings?.map(warning => <Notice key={warning} tone="caution">{buildWords(warning)}</Notice>)}
    {active && !build.stalled && build.awake && <p className="build-awake muted" data-awake={build.awake}>{t(`build.awake.${build.awake}` as MessageKey)}</p>}
    {build.status === 'failed' && build.error && <Notice tone="error">{buildWords(build.error)}</Notice>}
    {build.status === 'failed' && !reviewOnly && <div data-ui="actions"><Button type="button" variant="primary" disabled={busy} onClick={() => void act(resumeBuild)}>{t('build.resume')}</Button>
      <span className="muted">{t('build.resumeHint')}</span></div>}
    {build.status !== 'completed' && made}
    {build.source && build.split && <section className="build-rows" aria-labelledby={`rows-${build.build_id}`}>
      <h4 id={`rows-${build.build_id}`}>{t('own.report')}</h4>
      <p className="muted" dir="auto">{t('own.version', { name: madeName(build.source.dataset_name), version: build.source.revision_no })}</p>
      <RowCounts split={build.split} />
    </section>}
    {!evaluation && build.approved_at && <Approval build={build} />}
    {evaluation && <section className="build-scorecard" aria-labelledby={`score-${build.build_id}`} data-verdict={evaluation.outcome}>
      <h4 id={`score-${build.build_id}`}>{t('build.scorecard')}</h4>
      {next ? <VersionScores evaluation={evaluation} version={build.model.version} cases={build.result.cases ?? []} /> : <>
        <BlindTestOutcome outcome={evaluation.outcome} next />
        <BlindTestScores cases={evaluation.cases} model={{ passed: evaluation.trained_passed, score: evaluation.trained_score, range: evaluation.trained_range ?? null }}
          base={{ passed: evaluation.base_passed, score: evaluation.base_score, range: evaluation.base_range ?? null }} />
        <BlindTestAuthor author={evaluation.test_author ?? 'unknown'} counts={evaluation.test_authors} />
      </>}
      <Approval build={build} />
      {build.test_version && <p className="build-approval">{t('build.testVersion', { name: madeName(build.test_version.name), version: build.test_version.version })} {build.test_version.used === 1 ? t('build.testUsedOnce') : t('build.testUsed', { count: build.test_version.used })}
        {build.test_version.add_fresh_cases && <> <strong>{t('build.addFresh')}</strong></>}</p>}
      <Disclosure summary={t('build.how')} variant="quiet"><ul className="build-how">
        <li>{t(next ? 'improve.how.blind' : 'build.how.blind', { cases: evaluation.cases })}</li>
        <li>{t(next ? 'improve.how.instructions' : 'build.how.instructions')}</li>
        <li>{next ? t('improve.how.pairs', { version: build.model.version, other: comparedWith(evaluation), wins: evaluation.wins, losses: evaluation.losses }) : t('build.how.pairs', { wins: evaluation.wins, losses: evaluation.losses })}</li>
        <li>{t('build.how.range')}</li>
        <li>{t('build.how.limits')}</li>
      </ul></Disclosure>
      {/* A next version has its own choice below, also when it could only be compared with the base model. */}
      {next || build.decision ? null : build.result.deployment && live === false ? <p className="muted">{t('built.wasLive', { name: build.result.deployment })}</p>
        : build.result.deployment ? (!live || usedAnyway) && <Notice tone="success" className="build-deployed"><Rocket size={16} aria-hidden="true" /><span>
          {/* The page of the model already says which version is live. */}
          {!live && t('build.deployed', { name: build.result.deployment })} {usedAnyway && t('build.usedAnyway', { outcome: t(`build.verdict.${usedAnyway}` as MessageKey) })}</span></Notice>
        : build.status === 'completed' && !reviewOnly && <UseAnyway name={appName ?? build.name} evaluation={evaluation} busy={busy} error={error} onUse={() => void act((key, id) => deployBuildAnyway(key, id, evaluation.outcome))} />}
      {!!build.result.cases?.length && (next ? <Disclosure summary={t('build.casesTitle')} variant="quiet"><CaseTable cases={build.result.cases} answers /></Disclosure> : <CaseTable cases={build.result.cases} answers />)}
    </section>}
    {preview && <section className="build-scorecard" aria-labelledby={`preview-${build.build_id}`}>
      <h4 id={`preview-${build.build_id}`}>{t('build.previewTitle')}</h4>
      <Notice tone="info" as="p">{t(`build.previewReason.${build.spec.task}` as MessageKey)}</Notice>
      <CaseTable cases={build.result.cases || []} answers unscored />
    </section>}
    {speed && <p className="build-speed"><strong>{t('build.speed', { ms: speed.median_ms })}</strong>{' '}
      <span className="muted">{t('build.speedDetail', { requested: speed.requested_ms, answers: speed.answers, computer: speed.computer })}</span></p>}
    {build.result?.learned && <LearnedFixes learned={build.result.learned} />}
    {build.decision && <VersionDecision build={build} busy={busy} error={error} readOnly={reviewOnly} goTo={toChoice} act={action => void act(action)} />}
    {build.status === 'completed' && <Disclosure summary={t('built.made')} variant="quiet"><div className="build-made">{made}</div></Disclosure>}
    <SentOutside record={build.sent} id={build.build_id} active={active} />
    {!reviewOnly && <DeleteBuild token={token} build={build} onDeleted={onDeleted} />}
  </section>;
}

/** Most cases were written by the teacher and looked at by nobody. It is said next to the approval, which stays the person's to give. */
const mostlyUnchecked = (cases: BuildCase[]) => cases.filter(item => !item.checked && item.author !== 'person').length * 2 > cases.length;

/** Who approved the blind test, and when. A build started with "skip" says that nobody did. */
function Approval({ build }: { build: BuildDetail }) {
  // A build that reuses a fixed test without a new check goes by the approval that test already has.
  const from = build.approved_at ? build : build.test_version;
  const { name, agent } = from?.approved_by ?? {};
  // Builds from before cases could be checked have no fixed test, and say nothing about it.
  const checked = build.approved_at && build.test_version ? <> {t('build.approvedChecked', { checked: checkedCases(build.test_cases), total: build.test_cases.length })}</> : null;
  if (!from?.approved_at) return build.review === 'skip' ? <p className="build-approval">{t('build.notApproved')}</p> : null;
  const when = new Date(from.approved_at).toLocaleString(getLocale(), { dateStyle: 'medium', timeStyle: 'short' });
  return <p className="build-approval">{name ? t(agent ? 'build.approvedThrough' : 'build.approvedBy', { name, agent: agent ?? '', when }) : t('build.approvedAt', { when })}{checked}{isActive(build.status) && <> {t('build.nothingElse')}</>}</p>;
}

/** A build that did not go live by itself: why, and a way to use it that names the outcome before anything happens. */
function UseAnyway({ name, evaluation, busy, error, onUse }: { name: string; evaluation: BuildEvaluation; busy: boolean; error: string; onUse(): void }) {
  const [asking, setAsking] = useState(false);
  const { outcome } = evaluation, proven = outcome === 'better';
  return <div className="build-anyway">
    <p>{t(`build.held.${outcome}` as MessageKey)}</p>
    {!asking ? <Button type="button" variant={proven ? 'primary' : undefined} disabled={busy} onClick={() => setAsking(true)}>{t(proven ? 'build.use' : 'build.useAnyway')}</Button>
      : <div className="build-anyway-ask" role="group" aria-label={t(proven ? 'build.use' : 'build.useAnyway')}>
        <p role="status"><strong>{t('build.useOutcome', { outcome: t(`build.verdict.${outcome}` as MessageKey), trained: evaluation.trained_passed, cases: evaluation.cases, base: evaluation.base_passed })}</strong> {t('build.useConfirm', { name })}</p>
        <div data-ui="actions"><Button type="button" variant="primary" autoFocus disabled={busy} onClick={onUse}><Rocket size={16} aria-hidden="true" />{t(proven ? 'build.use' : 'build.useAnyway')}</Button>
          <Button type="button" variant="quiet" disabled={busy} onClick={() => setAsking(false)}>{t('common.cancel')}</Button></div>
        {error && <Notice tone="error" role="alert">{error}</Notice>}
      </div>}
  </div>;
}

/** ``unscored`` shows the answers without Pass or Miss, for jobs a score would mislead on. */
function CaseTable({ cases, answers, unscored }: { cases: BuildCase[]; answers?: boolean; unscored?: boolean }) {
  const compared = answers && cases.some(item => item.compared_answer !== undefined);
  return <div className="build-cases" role="region" aria-label={t('build.casesTitle')} tabIndex={0}>
    <table>
      <thead><tr><th scope="col">{t('build.input')}</th><th scope="col">{t('build.expected')}</th>
        {answers && <><th scope="col">{t('build.base')}</th>{compared && <th scope="col">{t('improve.before')}</th>}<th scope="col">{t('build.trained')}</th></>}</tr></thead>
      <tbody>{cases.map((item, index) => <tr key={index}>
        <td dir="auto">{item.input}</td><td dir="auto" className="mono">{item.expected}</td>
        {answers && <><td dir="auto">{unscored ? item.base_answer : <Answer text={item.base_answer} passed={item.base_passed} />}</td>
          {compared && <td dir="auto">{unscored ? item.compared_answer : <Answer text={item.compared_answer} passed={item.compared_passed} />}</td>}
          <td dir="auto">{unscored ? item.trained_answer : <Answer text={item.trained_answer} passed={item.trained_passed} />}</td></>}
      </tr>)}</tbody>
    </table>
  </div>;
}

function Answer({ text, passed }: { text?: string; passed?: boolean }) {
  return <span className="build-answer"><Badge tone={passed ? 'success' : 'error'}>{passed ? t('build.pass') : t('build.fail')}</Badge><span>{text}</span></span>;
}
