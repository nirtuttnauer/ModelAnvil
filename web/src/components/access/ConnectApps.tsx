import { shownModel } from '../../api/model-names';
import { useEffect, useState } from 'react';
import { KeyRound } from 'lucide-react';
import { errorMessage, getActiveProjectId } from '../../api/client';
import { CONNECT_APPS, MAX_OUTPUT_TOKENS, connectionSnippet, createAppKey, inferenceBaseUrl, loadConnectModels, type ConnectApp, type ConnectModel, type CreatedKey } from '../../api/connect-apps';
import { CopyResponseButton } from '../shared/MarkdownResponse';
import { Button, CommandLine, Notice, Select } from '../ui';
import './connect-apps.css';

/** Ready-to-paste settings for editors, agents and chat apps that speak the OpenAI chat API. */
export function ConnectApps({ token }: { token: string }) {
  const [models, setModels] = useState<ConnectModel[] | null>(null), [model, setModel] = useState('');
  const [app, setApp] = useState<ConnectApp>('continue'), [key, setKey] = useState<CreatedKey | null>(null);
  const [busy, setBusy] = useState(false), [error, setError] = useState('');
  const project = getActiveProjectId();
  useEffect(() => {
    const controller = new AbortController();
    loadConnectModels(token, controller.signal).then(values => {
      if (controller.signal.aborted) return;
      setModels(values); setModel(current => values.some(value => value.id === current) ? current : values[0]?.id || '');
    }).catch(e => { if (!controller.signal.aborted) { setModels([]); setError(errorMessage(e)); } });
    return () => controller.abort();
  }, [token, project]);
  async function create() {
    if (!project) return;
    setBusy(true); setError('');
    try { setKey(await createAppKey(token, project, CONNECT_APPS.find(item => item.id === app)?.label || app)); }
    catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  const baseUrl = inferenceBaseUrl(window.location.origin);
  const selected = models?.find(value => value.id === model), choice = CONNECT_APPS.find(item => item.id === app)!;
  const snippet = selected ? connectionSnippet(app, { baseUrl, model: selected, key: key?.secret }) : '';
  return <div className="connect-apps">
    <p>ModelAnvil serves this project's models through an OpenAI-compatible API. Point any app that accepts an OpenAI base URL at it.</p>
    <dl className="connect-apps-facts">
      <div><dt>Base URL</dt><dd><CommandLine className="connect-apps-value" command={baseUrl} label="Base URL" /></dd></div>
      <div><dt>API key</dt><dd>{key
        ? <><CommandLine className="connect-apps-value" command={key.secret} label="API key" /><small>Shown once. It can chat with this project's models only. An administrator can revoke it.</small></>
        : <><Button type="button" size="sm" disabled={busy || !project} onClick={() => void create()}><KeyRound size={15} aria-hidden="true" />{busy ? 'Creating…' : 'Create a key for this project'}</Button>
          {!project && <small>Select a project first.</small>}</>}</dd></div>
    </dl>
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    <div data-ui="field-grid">
      <Select label="App" value={app} onChange={event => setApp(event.target.value as ConnectApp)}>{CONNECT_APPS.map(item => <option key={item.id} value={item.id}>{item.label}</option>)}</Select>
      <Select label="Model" value={model} disabled={!models?.length} onChange={event => setModel(event.target.value)}>
        {models === null ? <option value="">Loading models…</option> : models.length ? models.map(value => <option key={value.id} value={value.id}>{value.deployment ? value.name : shownModel(value)}</option>) : <option value="">No chat models in this project</option>}
      </Select>
    </div>
    {selected && <section className="connect-apps-snippet" aria-label={`${choice.label} settings`}>
      <div className="connect-apps-snippet-heading"><p>{choice.note}</p><CopyResponseButton text={snippet} label="Copy code" /></div>
      <pre><code>{snippet}</code></pre>
    </section>}
    <p className="muted">Local models reply with up to {MAX_OUTPUT_TOKENS} tokens; longer limits from apps are lowered and reported in the X-ModelAnvil-Compatibility header. Sampling options that would change the answer, such as top_p below 1 or stop sequences, are refused rather than ignored. Agents that call tools need the native tool model. Codex CLI now needs the Responses API, which ModelAnvil does not serve yet.</p>
  </div>;
}
