import { useEffect, useState } from 'react';
import { Bot, CircleCheck, ShieldAlert, ShieldCheck } from 'lucide-react';
import { errorMessage } from '../../api/client';
import { PENDING_KEY, decideAgentRequest, loadAgentRequest, type AgentRequest } from '../../api/agent-access';
import { Badge, Button, Checkbox, Notice, Select } from '../ui';
import './agent-access.css';

const ROLE_NAMES: Record<string, string> = { viewer: 'viewer', reviewer: 'reviewer', engineer: 'engineer', manager: 'manager', admin: 'admin', owner: 'owner' };

/** Full-page sign-in approval for an agent that asked to use this workspace over MCP. */
export function AgentConsent({ token, handle, onDone }: { token: string; handle: string; onDone(): void }) {
  const [request, setRequest] = useState<AgentRequest | null>(null);
  const [chosen, setChosen] = useState<string[]>([]);
  const [project, setProject] = useState('');
  const [busy, setBusy] = useState(false), [error, setError] = useState(''), [done, setDone] = useState<'approved' | 'denied' | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    loadAgentRequest(token, handle, controller.signal).then(value => {
      if (controller.signal.aborted) return;
      setRequest(value);
      setChosen(value.scopes.filter(scope => scope.requested && scope.allowed).map(scope => scope.name));
      setProject(value.projects[0]?.id ?? '');
    }).catch(e => { if (!controller.signal.aborted) setError(errorMessage(e)); });
    return () => controller.abort();
  }, [token, handle]);

  async function decide(decision: 'approve' | 'deny') {
    if (!request) return;
    setBusy(true); setError('');
    try {
      const { redirect_to } = await decideAgentRequest(token, handle, decision, decision === 'approve' ? { scopes: chosen, project_id: project || null } : {});
      setDone(decision === 'approve' ? 'approved' : 'denied');
      try { sessionStorage.removeItem(PENDING_KEY); } catch { /* storage blocked */ }
      window.location.assign(redirect_to);
    } catch (e) { setError(errorMessage(e)); }
    finally { setBusy(false); }
  }
  const toggle = (name: string, on: boolean) => setChosen(current => {
    const next = on ? [...new Set([...current, name])] : current.filter(value => value !== name);
    // Every write permission needs read access to what it changes.
    return next.some(value => value !== 'modelanvil:read') && !next.includes('modelanvil:read') ? ['modelanvil:read', ...next] : next;
  });
  const writes = chosen.filter(name => name !== 'modelanvil:read').length;
  const client = request?.client;

  return <main className="welcome-screen agent-consent">
    <div className="welcome-intro">
      <img className="welcome-logo-light" src={`${import.meta.env.BASE_URL}brand/modelanvil-logo.svg`} alt="ModelAnvil" width="220" /><img className="welcome-logo-dark" src={`${import.meta.env.BASE_URL}brand/modelanvil-logo-reversed.svg`} alt="ModelAnvil" width="220" />
      <h1>{client ? <><span className="agent-consent-name">{client.name}</span> wants to work in ModelAnvil</> : 'Connect an agent'}</h1>
      <p>An agent that connects can use ModelAnvil’s tools for you: find models and data, train, evaluate and deploy, within the permissions you choose here.</p>
      {client && <ul className="agent-consent-facts">
        <li>{client.verified_domain
          ? <><ShieldCheck size={18} aria-hidden="true" /><span>Published by <strong>{client.verified_domain}</strong></span></>
          : <><ShieldAlert size={18} aria-hidden="true" /><span>Self-registered app. ModelAnvil can’t confirm who made it, so only approve an agent you just started.</span></>}</li>
        <li><Bot size={18} aria-hidden="true" /><span>Returns to <code>{client.redirect_host}</code> after you decide</span></li>
      </ul>}
    </div>
    <section className="welcome-card agent-consent-card" aria-labelledby="agent-consent-title" aria-busy={busy || (!request && !error)}>
      {done ? <div className="agent-consent-done" role="status">
        <CircleCheck size={28} aria-hidden="true" />
        <h2 id="agent-consent-title">{done === 'approved' ? `${client?.name ?? 'The agent'} is connected` : 'Request declined'}</h2>
        <p>{done === 'approved' ? 'Returning to your agent. If nothing happens, you can close this tab.' : 'Nothing was shared. You can close this tab.'}</p>
        <Button onClick={onDone}>Open ModelAnvil</Button>
      </div> : <>
        <h2 id="agent-consent-title">Choose what it can do</h2>
        <p>You can change or remove this later in Settings, under Connect agents.</p>
        {error && <Notice tone="error" role="alert">{error}{!request && <Button type="button" onClick={onDone}>Open ModelAnvil</Button>}</Notice>}
        {!request && !error && <p role="status" className="muted">Loading the request…</p>}
        {request && <form className="agent-consent-form" onSubmit={event => { event.preventDefault(); void decide('approve'); }}>
          <Select label="Project" value={project} onChange={event => setProject(event.target.value)} disabled={busy}
            hint={project ? 'The agent can only see and change this project.' : 'The agent can work in every project you can open.'}>
            {request.projects.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
            {request.any_project_allowed && <option value="">All projects</option>}
          </Select>
          <fieldset className="agent-consent-scopes">
            <legend>Permissions</legend>
            {request.scopes.filter(scope => scope.requested).map(scope => <Checkbox key={scope.name} checked={chosen.includes(scope.name)}
              disabled={busy || !scope.allowed || (scope.name === 'modelanvil:read' && writes > 0)}
              onChange={event => toggle(scope.name, event.target.checked)}
              label={<span className="agent-consent-scope-label">{scope.label}{scope.name !== 'modelanvil:read' && <Badge tone={scope.role === 'manager' ? 'caution' : 'neutral'}>{scope.role === 'manager' ? 'Manager' : 'Changes data'}</Badge>}</span>}
              hint={scope.allowed ? scope.description : `Needs the ${ROLE_NAMES[scope.role] ?? scope.role} role. You are ${ROLE_NAMES[request.role] ?? request.role}.`} />)}
          </fieldset>
          <div className="agent-consent-actions" data-ui="actions">
            <Button type="button" disabled={busy} onClick={() => void decide('deny')}>Decline</Button>
            <Button type="submit" variant="primary" disabled={busy || chosen.length === 0}>{busy ? 'Connecting…' : 'Allow access'}</Button>
          </div>
        </form>}
      </>}
    </section>
  </main>;
}
