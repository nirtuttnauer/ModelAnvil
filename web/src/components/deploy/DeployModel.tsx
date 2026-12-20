import { useEffect, useState } from 'react';
import { History, KeyRound, Radio, Rocket, Undo2 } from 'lucide-react';
import { errorMessage, getActiveProjectId } from '../../api/client';
import { createAppKey, inferenceBaseUrl, type CreatedKey } from '../../api/connect-apps';
import { deployIntent, deployModel, deploymentSnippet, historyLabel, listDeployments, nameProblem, rollbackDeployment, suggestedName, type Deployment } from '../../api/deployments';
import { CopyResponseButton } from '../shared/MarkdownResponse';
import { CanaryCard } from './LiveDeployments';
import { CANARY_DEFAULTS, canaryAvailable, startCanary } from '../../api/canary';
import { t } from '../../i18n';
import { Button, CommandLine, Disclosure, MultilineControl, Notice, SegmentedControl, Select, StatusBadge, TextControl } from '../ui';
import './deploy-model.css';

type Snippet = 'curl' | 'python';

/** One step from a trained model to an API name apps can call; redeploys and rollbacks swap the model behind it. */
export function DeployModel({ token, modelVersionId, modelLabel, plainPrompt = false }: { token: string; modelVersionId: string; modelLabel: string; plainPrompt?: boolean }) {
  const [deployments, setDeployments] = useState<Deployment[] | null>(null);
  const [name, setName] = useState(''), [touched, setTouched] = useState(false);
  const [systemPrompt, setSystemPrompt] = useState(''), [maxTokens, setMaxTokens] = useState('');
  const [busy, setBusy] = useState(false), [error, setError] = useState('');
  const [key, setKey] = useState<CreatedKey | null>(null), [snippet, setSnippet] = useState<Snippet>('python');
  const project = getActiveProjectId();
  useEffect(() => {
    const controller = new AbortController();
    listDeployments(token, controller.signal).then(values => {
      if (controller.signal.aborted) return;
      setDeployments(values);
      const live = values.find(value => value.model_version_id === modelVersionId);
      setName(current => current || (live ? live.name : suggestedName(modelLabel)));
      if (live) { setSystemPrompt(live.system_prompt); setMaxTokens(live.max_tokens ? String(live.max_tokens) : ''); }
    }).catch(e => { if (!controller.signal.aborted) { setDeployments([]); setError(errorMessage(e)); } });
    return () => controller.abort();
  }, [token, project, modelVersionId]);
  const existing = deployments?.find(value => value.name === name);
  const live = existing?.model_version_id === modelVersionId ? existing : deployments?.find(value => value.model_version_id === modelVersionId && !touched);
  const problem = nameProblem(name), intent = deployIntent(existing, modelVersionId);
  function replace(next: Deployment) { setDeployments(current => [...(current || []).filter(value => value.name !== next.name), next].sort((a, b) => a.name.localeCompare(b.name))); }
  async function deploy() {
    if (problem) return;
    setBusy(true); setError('');
    try { const next = await deployModel(token, { name, model_version: modelVersionId, system_prompt: systemPrompt, max_tokens: maxTokens ? Number(maxTokens) : undefined }); replace(next); setTouched(false); }
    catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  async function tryCanary(target: Deployment) {
    setBusy(true); setError('');
    try {
      const state = await startCanary(token, target.name, { model_version: modelVersionId });
      replace({ ...target, canary: state.running });
    } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  async function rollback(target: Deployment) {
    setBusy(true); setError('');
    try { replace(await rollbackDeployment(token, target.name)); } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  async function createKey() {
    if (!project) return;
    setBusy(true); setError('');
    try { setKey(await createAppKey(token, project, `deployment ${name}`)); } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  const baseUrl = inferenceBaseUrl(window.location.origin);
  const shown = live || (existing?.model_version_id === modelVersionId ? existing : undefined);
  const code = shown ? deploymentSnippet(snippet, baseUrl, shown, key?.secret) : '';
  return <section className="deploy-model" aria-labelledby="deploy-model-title">
    <div className="deploy-model-head">
      <span className="deploy-model-icon" aria-hidden="true"><Rocket size={18} /></span>
      <div>
        <h3 id="deploy-model-title">Use it from your apps</h3>
        <p>Give this model a name. Apps call that name on the OpenAI-compatible API, so when you deploy a better model under the same name later, nothing in the app changes.</p>
      </div>
      {shown && <StatusBadge status="ready" tone="success" label={`Live as ${shown.name}`} />}
    </div>
    <div className="deploy-model-form">
      <TextControl label="Deployment name" value={name} spellCheck={false} autoComplete="off" disabled={busy || deployments === null}
        error={touched && problem ? problem : undefined} hint={!problem ? <>Apps send <code>"model": "{name}"</code></> : undefined}
        onChange={event => { setName(event.target.value.trim().toLowerCase()); setTouched(true); }} />
      <Button type="button" variant="primary" disabled={busy || !!problem || deployments === null} onClick={() => void deploy()}>
        <Rocket size={16} aria-hidden="true" />{busy ? 'Deploying…' : intent.label}</Button>
    </div>
    {deployments !== null && !problem && <p className="deploy-model-intent">{intent.detail}</p>}
    {existing && canaryAvailable(deployments) && !existing.canary && existing.model_version_id !== modelVersionId && !problem && <div className="deploy-model-canary">
      <Button type="button" size="sm" disabled={busy} onClick={() => void tryCanary(existing)}><Radio size={15} aria-hidden="true" />{t('canary.tryFirst', { percent: String(CANARY_DEFAULTS.percent) })}</Button>
      <small className="muted">{t('canary.tryFirstHint', { count: String(CANARY_DEFAULTS.min_requests), minutes: String(CANARY_DEFAULTS.minutes) })}</small>
    </div>}
    {existing?.canary && <CanaryCard token={token} name={existing.name} canary={existing.canary} onDone={(_, next) => replace({ ...next, canary: null })} />}
    <Disclosure summary="Defaults for apps (optional)" variant="quiet">
      <div className="deploy-model-defaults">
        <MultilineControl label="System prompt" rows={3} value={systemPrompt} disabled={busy || plainPrompt} maxLength={8000}
          hint={plainPrompt ? 'This model answers one plain prompt, so it has no system prompt.' : 'Added when a request has no system message of its own.'}
          onChange={event => setSystemPrompt(event.target.value)} />
        <Select label="Reply length" hint="Used when a request does not set max_tokens." value={maxTokens} disabled={busy} onChange={event => setMaxTokens(event.target.value)}
          options={[{ value: '', label: 'Model default' }, ...['64', '128', '256'].map(value => ({ value, label: `${value} tokens` }))]} />
      </div>
    </Disclosure>
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {shown && <div className="deploy-model-live">
      <dl className="deploy-model-facts">
        <div><dt>Base URL</dt><dd><CommandLine className="deploy-model-value" command={baseUrl} label="Base URL" /></dd></div>
        <div><dt>Model</dt><dd><CommandLine className="deploy-model-value" command={shown.name} label="Model" /></dd></div>
        <div><dt>API key</dt><dd>{key
          ? <><CommandLine className="deploy-model-value" command={key.secret} label="API key" /><small>Shown once. It can chat with this project's models only.</small></>
          : <Button type="button" size="sm" disabled={busy || !project} onClick={() => void createKey()}><KeyRound size={15} aria-hidden="true" />Create a key for this project</Button>}</dd></div>
      </dl>
      <div className="deploy-model-snippet">
        <div className="deploy-model-snippet-head">
          <SegmentedControl<Snippet> label="Example" value={snippet} onChange={setSnippet} options={[{ value: 'python', label: 'Python' }, { value: 'curl', label: 'curl' }]} />
          <CopyResponseButton text={code} label="Copy code" />
        </div>
        <pre><code>{code}</code></pre>
      </div>
      <div className="deploy-model-history">
        <h4><History size={15} aria-hidden="true" />Recent changes</h4>
        <ol>{shown.history.slice(0, 3).map(entry => <li key={entry.at + entry.action}><span>{historyLabel(entry)}</span><time dateTime={entry.at}>{new Date(entry.at).toLocaleString()}</time></li>)}</ol>
        {shown.can_roll_back && <Button type="button" size="sm" variant="quiet" disabled={busy} onClick={() => void rollback(shown)}><Undo2 size={15} aria-hidden="true" />Roll back to the previous model</Button>}
      </div>
    </div>}
  </section>;
}
