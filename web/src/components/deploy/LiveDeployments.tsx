import { shownModel, shownRevision } from '../../api/model-names';
import { useEffect, useState } from 'react';
import { BookOpen, Radio, Undo2, Rocket } from 'lucide-react';
import { Badge, Button, Disclosure, Notice, Section, Stat, StatRow } from '../ui';
import { errorMessage } from '../../api/client';
import type { Deployment } from '../../api/deployments';
import { badRate, canaryProgress, loadCanary, loadMemory, pct, promoteCanary, rollbackCanary, topReasons,
  type Canary, type CanaryState, type MemoryEntry, type ModelMemory } from '../../api/canary';
import { t, tp, useLocale, type MessageKey } from '../../i18n';
import './live-deployments.css';

const CANARY_TONE = { running: 'info', promoted: 'success', rolled_back: 'caution', stopped: 'neutral', cancelled: 'neutral' } as const;

/** A new version answering a share of a deployment's traffic: how it is doing next to the live one, with promote and roll back. */
export function CanaryCard({ token, name, canary, onDone }: { token: string; name: string; canary: Canary; onDone(next: Canary, deployment: Deployment): void }) {
  const locale = useLocale();
  const [busy, setBusy] = useState(''), [error, setError] = useState('');
  const progress = canaryProgress(canary);
  async function decide(kind: 'promote' | 'rollback') {
    setBusy(kind); setError('');
    try {
      const result = await (kind === 'promote' ? promoteCanary : rollbackCanary)(token, name);
      onDone(result.canary, result.deployment);
    } catch (e) { setError(errorMessage(e)); } finally { setBusy(''); }
  }
  const side = (counts: Canary['canary']) => badRate(counts) ?? t('canary.noAnswers');
  return <div className="canary-card" role="group" aria-label={t('canary.title', { candidate: canary.built_version ? shownModel(canary) : canary.candidate_label, percent: String(canary.percent) })}>
    <div className="canary-card-head">
      <Radio size={16} aria-hidden="true" />
      <strong dir="auto">{t('canary.title', { candidate: canary.built_version ? shownModel(canary) : canary.candidate_label, percent: String(canary.percent) })}</strong>
    </div>
    <div className="canary-card-progress">
      <progress value={progress.seen} max={progress.needed} aria-label={t('canary.progressLabel')} />
      <small className="muted">{t('canary.progress', { seen: String(progress.seen), needed: String(progress.needed) })}</small>
    </div>
    <StatRow>
      <Stat label={t('canary.newSide')} value={side(canary.canary)} hint={badRate(canary.canary) ? `${t('canary.bad')} · ${tp('canary.answers', canary.canary.requests)}` : undefined} />
      <Stat label={t('canary.liveSide')} value={side(canary.stable)} hint={badRate(canary.stable) ? `${t('canary.bad')} · ${tp('canary.answers', canary.stable.requests)}` : undefined} />
    </StatRow>
    <p className="muted">{canary.pending === 'promote' ? t('canary.ready')
      : t('canary.decideAfter', { when: decideTime(canary.decide_after, locale) })}</p>
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    <div data-ui="actions">
      <Button type="button" size="sm" variant="primary" disabled={!!busy} onClick={() => void decide('promote')}><Rocket size={15} aria-hidden="true" />{t('canary.promote')}</Button>
      <Button type="button" size="sm" disabled={!!busy} onClick={() => void decide('rollback')}><Undo2 size={15} aria-hidden="true" />{t('canary.rollback')}</Button>
    </div>
  </div>;
}

/** The decision time, with the day when it is not today (a canary can wait up to a day). */
function decideTime(value: string, locale: string) {
  const when = new Date(value);
  const sameDay = when.toDateString() === new Date().toDateString();
  return when.toLocaleString(locale, sameDay ? { hour: 'numeric', minute: '2-digit' } : { weekday: 'short', hour: 'numeric', minute: '2-digit' });
}

interface Live { canary: CanaryState | null; memory: ModelMemory | null }

/** Experimental: each deployment's canary on live traffic and what every version it served learned. */
export function LiveDeploymentsPanel({ token, deployments, onChanged }: { token: string; deployments: Deployment[]; onChanged(): void }) {
  const [states, setStates] = useState<Record<string, Live>>({});
  const [error, setError] = useState('');
  useEffect(() => {
    const c = new AbortController();
    Promise.all(deployments.map(d => Promise.all([loadCanary(token, d.name, c.signal).catch(() => null), loadMemory(token, d.name, c.signal).catch(() => null)])
      .then(([canary, memory]) => [d.name, { canary, memory }] as const)))
      .then(entries => { if (!c.signal.aborted) setStates(Object.fromEntries(entries)); })
      .catch(e => { if (!c.signal.aborted) setError(errorMessage(e)); });
    return () => c.abort();
  }, [token, deployments]);
  const first = Object.values(states)[0];
  if (!deployments.length || !first) return error ? <Notice tone="error" role="alert">{error}</Notice> : null;
  const canaryOn = !!first.canary?.available, memoryOn = !!first.memory?.available;
  const offLines = <>
    {!canaryOn && first.canary && <p className="muted inbox-experimental-off">{t('canary.off', { flag: first.canary.flag })}</p>}
    {!memoryOn && first.memory && <p className="muted inbox-experimental-off">{t('memory.off', { flag: first.memory.flag })}</p>}
  </>;
  if (!canaryOn && !memoryOn) return offLines;
  return <Section title={<span className="inbox-self-title"><BookOpen size={18} aria-hidden="true" />{t('rollout.title')}<Badge tone="info">{t('self.experimental')}</Badge></span>}
    description={t('rollout.intro')}>
    {offLines}
    <div className="inbox-self-list">{deployments.map(d => states[d.name] && <LiveDeployment key={d.name} token={token} deployment={d} state={states[d.name]}
      onCanary={(next, deployment) => {
        setStates(s => ({ ...s, [d.name]: { ...s[d.name], canary: s[d.name].canary && { ...s[d.name].canary!, running: null, recent: [next, ...s[d.name].canary!.recent] } } }));
        if (deployment.model_version_id !== d.model_version_id) onChanged();
      }} />)}</div>
  </Section>;
}

function LiveDeployment({ token, deployment, state, onCanary }: { token: string; deployment: Deployment; state: Live; onCanary(next: Canary, deployment: Deployment): void }) {
  const [notice, setNotice] = useState('');
  const memory = state.memory?.available ? state.memory : null;
  const canary = state.canary?.available ? state.canary : null;
  const sequences = new Map((memory?.entries ?? []).map(e => [e.model_version_id, e.sequence] as const));
  const headline = memory && memory.live_sequence ? [
    t('memory.headline', { sequence: String(memory.live_sequence) }),
    memory.fixes ? tp('memory.fixedTotal', memory.fixes) : '',
    pct(memory.first_accuracy) && pct(memory.latest_accuracy) ? t('memory.accuracy', { before: pct(memory.first_accuracy)!, after: pct(memory.latest_accuracy)! }) : '',
  ].filter(Boolean).join(' · ') : '';
  return <article className="inbox-self-item" aria-labelledby={`live-${deployment.name}`}>
    <header className="inbox-self-head">
      <h3 id={`live-${deployment.name}`}>{deployment.name}</h3>
      <small className="muted">{t('inbox.setup.serves', { model: shownRevision(deployment, ' v') })}</small>
    </header>
    {headline && <p className="live-headline">{headline}</p>}
    {notice && <Notice tone="success" role="status">{notice}</Notice>}
    {canary?.running && <CanaryCard token={token} name={deployment.name} canary={canary.running} onDone={(next, updated) => {
      setNotice(next.status === 'promoted' ? t('canary.promoted', { name: deployment.name }) : t('canary.rolledBack'));
      onCanary(next, updated);
    }} />}
    {memory && (memory.entries.length
      ? <ol className="memory-timeline">{memory.entries.slice(0, 5).map(entry => <MemoryItem key={entry.entry_id} entry={entry} replaced={entry.previous_version_id ? sequences.get(entry.previous_version_id) : undefined} />)}</ol>
      : <p className="muted">{t('memory.empty')}</p>)}
    {memory && memory.entries.length > 5 && <Disclosure summary={t('memory.title')} variant="quiet">
      <ol className="memory-timeline">{memory.entries.slice(5).map(entry => <MemoryItem key={entry.entry_id} entry={entry} replaced={entry.previous_version_id ? sequences.get(entry.previous_version_id) : undefined} />)}</ol>
    </Disclosure>}
    {canary && canary.recent.length > 0 && <Disclosure summary={tp('canary.recent', canary.recent.length)} variant="quiet">
      <ol className="inbox-cycles">{canary.recent.map(row => <li key={row.canary_id}>
        <div className="inbox-meta">
          <Badge tone={CANARY_TONE[row.status]}>{t(`canary.status.${row.status}` as MessageKey)}</Badge>
          <small className="muted" dir="auto">{row.built_version ? shownModel(row) : row.candidate_label}</small>
          <small className="muted"><time dateTime={row.created_at}>{new Date(row.created_at).toLocaleString()}</time></small>
        </div>
        {row.reason && <p dir="auto">{row.reason}</p>}
      </li>)}</ol>
    </Disclosure>}
  </article>;
}

function howLabel(entry: MemoryEntry): string {
  if (entry.how === 'rollback') return t('memory.how.rollback');
  if (entry.how === 'canary') return t('memory.how.canary');
  return entry.learned.source === 'self_improvement' ? t('memory.how.self') : t('memory.how.deploy');
}

function MemoryItem({ entry, replaced }: { entry: MemoryEntry; replaced?: number }) {
  const locale = useLocale();
  const { learned, scores, canary } = entry;
  const reasons = topReasons(entry).map(([reason, count]) => `${t(`inbox.reason.${reason}` as MessageKey)} ${count}`).join(', ');
  const before = pct(scores.baseline_accuracy), after = pct(scores.candidate_accuracy);
  const canaryRate = canary.requests ? badRate({ requests: canary.requests, bad: canary.bad ?? 0 }) : null;
  const liveRate = canary.live_requests ? badRate({ requests: canary.live_requests, bad: canary.live_bad ?? 0 }) : null;
  return <li>
    <div className="inbox-meta">
      <Badge tone={entry.how === 'rollback' ? 'caution' : 'success'}>{t('memory.version', { sequence: String(entry.sequence) })}</Badge>
      <strong dir="auto">{shownRevision(entry, ' v')}</strong>
      <small className="muted">{howLabel(entry)}{replaced && replaced !== entry.sequence ? ` · ${t('memory.replaced', { sequence: String(replaced) })}` : ''}</small>
      <small className="muted"><time dateTime={entry.at}>{new Date(entry.at).toLocaleString(locale)}</time></small>
    </div>
    <ul className="memory-facts">
      {learned.source === 'self_improvement' && !!learned.fix_count && <li>{tp('memory.fixed', learned.fix_count)}{reasons ? ` (${reasons})` : ''}</li>}
      {learned.source === 'training_run' && <li dir="auto">{t('memory.trained', { dataset: learned.dataset || '—', steps: (learned.total_steps ?? 0).toLocaleString(locale), base: learned.base_model || '—' })}</li>}
      {learned.source === 'none' && <li className="muted">{t('memory.untracked')}</li>}
      {before && after && <li>{t('memory.scores', { after, before, count: String(scores.sample_count ?? '—') })}</li>}
      {!!scores.improved_slices?.length && <li dir="auto">{t('memory.improved', { slices: scores.improved_slices.join(', ') })}</li>}
      {!!scores.regressed_slices?.length && <li dir="auto">{t('memory.regressed', { slices: scores.regressed_slices.join(', ') })}</li>}
      {canaryRate && <li>{t('memory.canary', { percent: String(canary.percent), minutes: String(canary.minutes), rate: canaryRate, live: liveRate ?? '—' })}</li>}
    </ul>
    {!!learned.fixes?.length && <Disclosure summary={tp('memory.showFixes', learned.fixes.length)} variant="quiet">
      <ul className="memory-fixes">{learned.fixes.map((fix, index) => <li key={index}>
        <Badge tone="neutral">{t(`inbox.reason.${fix.reason}` as MessageKey)}</Badge>
        <dl>
          <div><dt>{t('memory.question')}</dt><dd dir="auto">{fix.question}</dd></div>
          <div><dt>{t('memory.before')}</dt><dd dir="auto">{fix.bad || '—'}</dd></div>
          {fix.fixed && <div><dt>{t('memory.taught')}</dt><dd dir="auto">{fix.fixed}</dd></div>}
        </dl>
      </li>)}</ul>
    </Disclosure>}
    {learned.text_expired && <p className="muted">{t('memory.textExpired')}</p>}
  </li>;
}
