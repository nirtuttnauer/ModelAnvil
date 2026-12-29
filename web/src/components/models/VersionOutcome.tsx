import { useEffect, useId, useRef, useState } from 'react';
import { MessageSquare, Rocket } from 'lucide-react';
import { Button, Checkbox, Disclosure, LinkButton, Notice } from '../ui';
import { isNext, type BuildCase, type BuildDetail, type BuildEvaluation } from '../../api/model-builds';
import { changedCases, compareAgain, keepVersion, liveNeeds, makeLive } from '../../api/next-versions';
import { t, tp, type MessageKey } from '../../i18n';
import { BlindTestAuthor, BlindTestScores, Outcome } from './BlindTestScores';
import { otherVersion } from './NextVersionPlan';
import './next-version.css';

/** The other side of a finished comparison. It may have stopped being live since, so only its number is said. */
export const comparedWith = ({ against, against_version: version }: BuildEvaluation) => otherVersion(version ? 'previous' : against, version);

/** The blind test of a next version: against the version it would replace, with what got better and what got worse. */
export function VersionScores({ evaluation, version, cases }: { evaluation: BuildEvaluation; version: number; cases: BuildCase[] }) {
  if (!isNext(evaluation)) return null;
  const { outcome, against, against_version: number } = evaluation, other = comparedWith(evaluation), { gained, lost } = changedCases(cases);
  return <>
    <Outcome outcome={outcome} title={t(`improve.verdict.${outcome}` as MessageKey, { other })} body={t(`improve.verdict.${outcome}.body` as MessageKey)} />
    <BlindTestScores cases={evaluation.cases} model={{ passed: evaluation.trained_passed, score: evaluation.trained_score, range: evaluation.trained_range ?? null }}
      base={{ passed: evaluation.base_passed, score: evaluation.base_score, range: evaluation.base_range ?? null }} name={t('improve.side.mine', { version })}
      compared={{ name: t(against === 'live' ? number ? 'improve.side.live' : 'improve.side.liveUnknown' : 'improve.side.previous', { version: number ?? '' }),
        passed: evaluation.compared_passed ?? 0, score: evaluation.compared_score ?? null, range: evaluation.compared_range ?? null }} />
    <div className="next-changes">
      <Changed cases={lost} side="lost" none="improve.lostNone" open />
      <Changed cases={gained} side="gained" none="improve.gainedNone" />
    </div>
    <BlindTestAuthor author={evaluation.test_author ?? 'unknown'} counts={evaluation.test_authors} />
  </>;
}

function Changed({ cases, side, none, open }: { cases: BuildCase[]; side: 'gained' | 'lost'; none: MessageKey; open?: boolean }) {
  if (!cases.length) return <p className="next-none">{t(none)}</p>;
  return <Disclosure summary={tp(`improve.${side}`, cases.length)} open={open} data-side={side}>
    <ul className="next-rows" tabIndex={0}>{cases.map(item => <li key={item.id}><span dir="auto">{item.input}</span>
      <dl><div><dt>{t('build.expected')}</dt><dd dir="auto">{item.expected}</dd></div><div><dt>{t('improve.before')}</dt><dd dir="auto">{item.compared_answer}</dd></div><div><dt>{t('improve.now')}</dt><dd dir="auto">{item.trained_answer}</dd></div></dl></li>)}</ul>
  </Disclosure>;
}

/** Whether the corrections were learned. Training examples, so they are kept apart from the blind test. */
export function LearnedFixes({ learned }: { learned: NonNullable<BuildDetail['result']['learned']> }) {
  return <div className="next-learned"><Disclosure summary={learned.right === null ? tp('improve.learnedUnscored', learned.asked) : tp('improve.learned', learned.asked, { right: learned.right })}>
    <ul className="next-rows" tabIndex={0}>{learned.cases.map(item => <li key={item.id} data-missed={item.trained_passed === false || undefined}><span dir="auto">{item.input}</span>
      <dl><div><dt>{t('improve.correct')}</dt><dd dir="auto">{item.answer}</dd></div><div><dt>{t('improve.now')}</dt><dd dir="auto">{item.trained_answer}</dd></div></dl></li>)}</ul>
  </Disclosure><p className="muted">{t('improve.learnedHint')}</p></div>;
}

/** The person's choice about a finished next version. Nothing here happens by itself. */
export function VersionDecision({ build, busy, error, readOnly, goTo = 0, act }: {
  build: BuildDetail; busy: boolean; error: string; readOnly?: boolean; /** Goes up each time the reader asks to be taken here. */ goTo?: number; act(action: (token: string, id: string) => Promise<BuildDetail>): void;
}) {
  const id = useId(), [asking, setAsking] = useState(false), [agreed, setAgreed] = useState(false);
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => { if (goTo) heading.current?.focus(); }, [goTo]);
  const choice = build.decision, version = build.model.version;
  if (!choice) return null;
  const outcome = build.result.evaluation?.outcome ?? 'not_scored', needs = liveNeeds(outcome), used = build.result.used;
  if (choice.live) return <Notice tone="success" className="build-deployed"><Rocket size={16} aria-hidden="true" /><span>{t('improve.live', { version, name: choice.name })}{used?.by.name ? ` ${t('improve.chosenBy', { person: used.by.name })}` : ''}</span></Notice>;
  const live = otherVersion('live', choice.live_version);
  const use = () => act((token, buildId) => makeLive(token, buildId, outcome));
  const tryIt = build.result.trained_model && <LinkButton variant="quiet" href={`#chat?model_version=${encodeURIComponent(build.result.trained_model)}`}><MessageSquare size={16} aria-hidden="true" />{t('improve.try')}</LinkButton>;
  return <section className="next-decision" aria-labelledby={id}>
    <h4 id={id} ref={heading} tabIndex={-1}>{t('improve.decide')}</h4>
    {choice.kept && <p role="status">{choice.live_version ? t('improve.kept', { live: choice.live_version, version }) : t('improve.keptUnknown', { version })}</p>}
    {choice.stopped && <Notice tone="error">{t('improve.stopped', { reason: choice.stopped })}</Notice>}
    {choice.compare_again ? <>
      <Notice tone="caution">{t('improve.changed', { other: live })}</Notice>
      <div data-ui="actions">{!readOnly && <Button type="button" variant="primary" disabled={busy} onClick={() => act(compareAgain)}>{t('improve.compareAgain')}</Button>}{tryIt}</div>
    </> : <>
      <p className="muted">{t('improve.decide.same', { name: choice.name })}</p>
      {!asking && <div data-ui="actions">
        {!readOnly && <Button type="button" variant={outcome === 'better' ? 'primary' : 'secondary'} disabled={busy} onClick={() => needs === 'nothing' ? use() : setAsking(true)}><Rocket size={16} aria-hidden="true" />{t('improve.use', { version })}</Button>}
        {!readOnly && choice.something_live && !choice.kept && <Button type="button" variant={outcome === 'worse' ? 'primary' : 'secondary'} disabled={busy} onClick={() => act(keepVersion)}>{choice.live_version ? t('improve.keep', { version: choice.live_version }) : t('improve.keepUnknown')}</Button>}
        {tryIt}
      </div>}
      {asking && <div className="build-anyway-ask">
        <p role="status">{t(`improve.warn.${outcome}` as MessageKey, { losses: build.result.evaluation?.losses ?? 0 })}</p>
        {needs === 'agree' && <Checkbox checked={agreed} disabled={busy} onChange={e => setAgreed(e.target.checked)} label={t('improve.agree')} />}
        <div data-ui="actions"><Button type="button" variant="primary" disabled={busy || needs === 'agree' && !agreed} onClick={use}>{t('improve.useAnyway', { version })}</Button>
          <Button type="button" variant="quiet" disabled={busy} onClick={() => { setAsking(false); setAgreed(false); }}>{t('common.cancel')}</Button></div>
      </div>}
    </>}
    {busy && !choice.compare_again && <p role="status" className="muted">{t('improve.using')}</p>}
    {error && <Notice tone="error" role="alert">{error}</Notice>}
  </section>;
}
