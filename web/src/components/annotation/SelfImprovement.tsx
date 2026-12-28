import { shownRevision } from '../../api/model-names';
import { useEffect, useState } from 'react';
import { FlaskConical, Play, Sparkles } from 'lucide-react';
import { Badge, Button, Checkbox, Disclosure, LinkButton, Notice, Section, Select, TextControl } from '../ui';
import { errorMessage } from '../../api/client';
import { deployModel, type Deployment } from '../../api/deployments';
import { ACTIVE_CYCLE, accuracyChange, loadSelfImprovement, localHour, runSelfImprovement, saveSelfImprovement, type ImprovementCycle, type SelfImprovement, type SelfImprovementPolicy } from '../../api/failure-inbox';
import { t, tp, useLocale, type MessageKey } from '../../i18n';

const TONE = { promoted: 'success', held: 'caution', failed: 'error', preparing: 'info', training: 'info', evaluating: 'info', canary: 'info' } as const;

/** Experimental: each deployment retrains on its fixes on a schedule and goes live only when the new version wins. */
export function SelfImprovementPanel({ token, deployments }: { token: string; deployments: Deployment[] }) {
  const [states, setStates] = useState<Record<string, SelfImprovement>>({});
  const [error, setError] = useState('');
  useEffect(() => {
    const c = new AbortController();
    Promise.all(deployments.map(d => loadSelfImprovement(token, d.name, c.signal).then(value => [d.name, value] as const)))
      .then(entries => { if (!c.signal.aborted) setStates(Object.fromEntries(entries)); })
      .catch(e => { if (!c.signal.aborted) setError(errorMessage(e)); });
    return () => c.abort();
  }, [token, deployments]);
  const first = Object.values(states)[0];
  if (!deployments.length || !first) return error ? <Notice tone="error" role="alert">{error}</Notice> : null;
  if (!first.available) return <p className="muted inbox-experimental-off">{t('self.off', { flag: first.flag })}</p>;
  return <Section title={<span className="inbox-self-title"><Sparkles size={18} aria-hidden="true" />{t('self.title')}<Badge tone="info">{t('self.experimental')}</Badge></span>}
    description={t('self.intro')}>
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    <div className="inbox-self-list">{deployments.map(d => states[d.name] && <DeploymentImprovement key={d.name} token={token} deployment={d} state={states[d.name]}
      onChange={value => setStates(s => ({ ...s, [d.name]: value }))} />)}</div>
  </Section>;
}

function DeploymentImprovement({ token, deployment, state, onChange }: { token: string; deployment: Deployment; state: SelfImprovement; onChange(value: SelfImprovement): void }) {
  const locale = useLocale();
  const [draft, setDraft] = useState<SelfImprovementPolicy>(state.policy ?? { enabled: false, cadence: 'nightly', hour_utc: 2, min_fixes: 5 });
  const [busy, setBusy] = useState(''), [error, setError] = useState(''), [notice, setNotice] = useState('');
  const changed = JSON.stringify(draft) !== JSON.stringify(state.policy ?? { ...draft, enabled: false });
  const running = state.cycles.some(c => ACTIVE_CYCLE.includes(c.status));
  async function act(label: string, work: () => Promise<string>) {
    setBusy(label); setError(''); setNotice('');
    try { setNotice(await work()); } catch (e) { setError(errorMessage(e)); } finally { setBusy(''); }
  }
  const save = () => act('save', async () => { const value = await saveSelfImprovement(token, deployment.name, draft); onChange(value); return value.policy?.enabled ? t('self.saved') : t('self.turnedOff'); });
  const runNow = () => act('run', async () => { const value = await runSelfImprovement(token, deployment.name); onChange(value); return t('self.started'); });
  const promote = (cycle: ImprovementCycle) => act(cycle.cycle_id, async () => {
    await deployModel(token, { name: deployment.name, model_version: cycle.candidate_version_id!, system_prompt: deployment.system_prompt || undefined,
      max_tokens: deployment.max_tokens ?? undefined, temperature: deployment.temperature });
    return t('self.deployed', { name: deployment.name });
  });

  return <article className="inbox-self-item" aria-labelledby={`self-${deployment.name}`}>
    <header className="inbox-self-head">
      <h3 id={`self-${deployment.name}`}>{deployment.name}</h3>
      <small className="muted">{t('inbox.setup.serves', { model: shownRevision(deployment, ' v') })}</small>
      {state.promoted > 0 && <Badge tone="success">{tp('self.promotedCount', state.promoted)}</Badge>}
    </header>
    {!state.has_recipe && <p className="muted">{t('self.noRecipe')}</p>}
    <Checkbox label={t('self.enable')} checked={draft.enabled} disabled={!!busy || !state.has_recipe} onChange={e => setDraft(d => ({ ...d, enabled: e.target.checked }))} />
    {draft.enabled && <div className="inbox-self-fields">
      <Select label={t('self.cadence')} value={draft.cadence} disabled={!!busy} onChange={e => setDraft(d => ({ ...d, cadence: e.target.value as 'nightly' | 'weekly' }))}
        options={[{ value: 'nightly', label: t('self.nightly') }, { value: 'weekly', label: t('self.weekly') }]} />
      <Select label={t('self.at')} value={String(draft.hour_utc)} disabled={!!busy} onChange={e => setDraft(d => ({ ...d, hour_utc: Number(e.target.value) }))}
        options={Array.from({ length: 24 }, (_, hour) => ({ value: String(hour), label: localHour(hour, locale) }))} />
      <TextControl label={t('self.minFixes')} type="number" min={1} max={1000} value={String(draft.min_fixes)} disabled={!!busy}
        onChange={e => setDraft(d => ({ ...d, min_fixes: Math.max(1, Math.min(1000, Number(e.target.value) || 1)) }))} />
    </div>}
    <div data-ui="actions">
      <Button type="button" size="sm" variant="primary" disabled={!!busy || !changed} onClick={() => void save()}>{busy === 'save' ? t('inbox.saving') : t('self.save')}</Button>
      {state.policy?.enabled && <Button type="button" size="sm" disabled={!!busy || running || !state.pending_fixes} onClick={() => void runNow()}><Play size={15} aria-hidden="true" />{t('self.runNow')}</Button>}
    </div>
    {state.policy?.enabled && <p className="muted">{state.next_run ? t('self.status', { count: String(state.pending_fixes), needed: String(state.policy.min_fixes), when: new Date(state.next_run).toLocaleString(locale, { weekday: 'short', hour: 'numeric', minute: '2-digit' }) }) : ''}</p>}
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {notice && <Notice tone="success" role="status">{notice}</Notice>}
    {state.cycles.length > 0 && <Disclosure summary={tp('self.history', state.cycles.length)} variant="quiet" open={running || undefined}>
      <ol className="inbox-cycles">{state.cycles.map(cycle => <li key={cycle.cycle_id}>
        <div className="inbox-meta">
          <Badge tone={TONE[cycle.status]}>{t(`self.cycle.${cycle.status}` as MessageKey)}</Badge>
          <small className="muted">{tp('self.cycleFixes', cycle.fixes)}{accuracyChange(cycle.gate) ? ` · ${accuracyChange(cycle.gate)}` : ''}</small>
          <small className="muted"><time dateTime={cycle.created_at}>{new Date(cycle.created_at).toLocaleString(locale)}</time></small>
        </div>
        {cycle.reason && <p dir="auto">{cycle.reason}</p>}
        <div data-ui="actions">
          {cycle.training_run_id && <LinkButton href={`#runs/training/${cycle.training_run_id}`} size="sm" variant="quiet">{t('self.openRun')}</LinkButton>}
          {cycle.status === 'held' && cycle.candidate_version_id && cycle.candidate_version_id !== deployment.model_version_id &&
            <Button type="button" size="sm" disabled={!!busy} onClick={() => void promote(cycle)}><FlaskConical size={15} aria-hidden="true" />{t('self.deployCandidate')}</Button>}
        </div>
      </li>)}</ol>
    </Disclosure>}
  </article>;
}
