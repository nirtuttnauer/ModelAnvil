import { shownBuild } from '../../api/model-names';
import { useEffect, useState } from 'react';
import { Button, Section, StatusBadge } from '../ui';
import { buildHash, buildLine, buildTimes, isActive, listBuilds, overnightBuilds, type BuildSummary } from '../../api/model-builds';
import { buildWords } from '../../api/build-words';
import { formatDuration } from '../../api/first-run';
import { useCanReview, useReviewOnly } from '../access/Access';
import { t, type MessageKey } from '../../i18n';

const REFRESH_MS = 30_000;
const STANDS = { live: 'build.line.serving', trying: 'improve.line.trying', waiting: 'improve.line.yours', kept_other: 'improve.line.kept', was_live: 'improve.line.wasLive', not_live: 'build.line.notDeployed' } as const;

function describe(build: BuildSummary): string {
  const line = buildLine(build);
  switch (line.kind) {
    case 'approve': return t('build.line.approve');
    case 'failed': return t('build.line.failed', { error: buildWords(line.error) || t('build.status.failed') });
    case 'step': return t('build.line.step', { done: line.done, total: line.total, title: buildWords(line.title) });
    case 'verdict': return [t(line.next && (line.verdict === 'better' || line.verdict === 'worse') ? `improve.line.${line.verdict}` : `build.verdict.${line.verdict}` as MessageKey),
      t(line.next ? 'improve.line.score' : 'build.line.score', { trained: line.trained, cases: line.cases, base: line.base }),
      // Nobody has said yet whether apps should get it.
      line.verdict === 'better' && line.standing.state === 'not_live' ? t('improve.line.yours') : t(STANDS[line.standing.state], { name: line.standing.name ?? '', percent: line.standing.percent ?? '' })].join(' · ');
    default: return t('build.line.finished');
  }
}

/** "42 min of work · 1 h 5 min waiting", or nothing for a build that did not count them. */
function timeLine(build: BuildSummary): string {
  const times = buildTimes(build);
  return times ? [t('build.worked', { time: formatDuration(times.worked) }), times.waited ? t('build.waited', { time: formatDuration(times.waited) }) : ''].filter(Boolean).join(' · ') : '';
}

/** The morning scorecard: what last night's builds did, and which ones need you. Hidden when there is nothing to show. */
export function BuildScorecard({ token, refreshKey, onNavigate, onBuilds }: {
  token: string; refreshKey: number; onNavigate: (page: string) => void;
  /** Every build of the project once the list has loaded, or null when it fails to load. */
  onBuilds?(builds: BuildSummary[] | null): void;
}) {
  const [builds, setBuilds] = useState<BuildSummary[] | null>(null);
  const [tick, setTick] = useState(0);
  const reviewOnly = useReviewOnly(), canReview = useCanReview();

  useEffect(() => {
    const controller = new AbortController();
    listBuilds(token, controller.signal)
      .then(rows => { if (!controller.signal.aborted) setBuilds(rows); })
      .catch(() => { if (!controller.signal.aborted) { setBuilds(null); onBuilds?.(null); } });
    return () => controller.abort();
  }, [token, refreshKey, tick, onBuilds]);

  const shown = overnightBuilds(builds || []);
  useEffect(() => { if (builds) onBuilds?.(builds); }, [builds, onBuilds]);
  const moving = shown.some(build => isActive(build.status));
  useEffect(() => {
    if (!moving) return;
    const timer = window.setTimeout(() => setTick(value => value + 1), REFRESH_MS);
    return () => window.clearTimeout(timer);
  }, [moving, tick]);

  // A choice made in another tab changes these lines, so they are read again when the reader comes back to this one.
  useEffect(() => {
    const back = () => { if (!document.hidden) setTick(value => value + 1); };
    document.addEventListener('visibilitychange', back);
    return () => document.removeEventListener('visibilitychange', back);
  }, []);

  if (!shown.length) return null;
  return <Section title={t('build.overnight')} description={t('build.overnightIntro')} variant="card"
    actions={!reviewOnly && <Button type="button" variant="quiet" onClick={() => onNavigate('Models')}>{t('home.allModels')}</Button>}>
    <ul className="work-rows build-scorecard">
      {shown.map(build => <li key={build.build_id} data-needs-you={build.status === 'waiting' || build.status === 'failed' ? '' : undefined}>
        <span>
          <strong>{shownBuild(build, builds || [])}</strong>
          <StatusBadge status={build.status} tone={build.status === 'waiting' ? 'caution' : undefined} label={t(build.status === 'waiting' && !canReview ? 'build.waitsForApproval' : `build.status.${build.status}` as MessageKey)} />
        </span>
        <a href={buildHash(build.build_id)} aria-label={t('build.openNamed', { name: shownBuild(build, builds || []) })}>{t('build.open')}</a>
        <small>{build.status === 'waiting' && !canReview ? t('build.testWaits') : describe(build)}</small>
        {timeLine(build) && <small>{timeLine(build)}</small>}
      </li>)}
    </ul>
  </Section>;
}
