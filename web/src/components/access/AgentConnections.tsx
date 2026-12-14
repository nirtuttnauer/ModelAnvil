import { useEffect, useRef, useState } from 'react';
import { Bot, PlugZap, ShieldCheck, Unplug } from 'lucide-react';
import { errorMessage } from '../../api/client';
import {
  AGENT_CLIENTS, loadAgentActivity, loadAgentGrants, loadAgentInfo, relativeTime, revokeAgentGrant, scopeLabel, updateAgentGrant,
  type AgentAccessInfo, type AgentActivity, type AgentClientId, type AgentGrant,
} from '../../api/agent-access';
import { CopyResponseButton } from '../shared/MarkdownResponse';
import { RemoteServers } from './RemoteServers';
import { Badge, Button, Checkbox, Disclosure, Notice, Select, Tab, TabList } from '../ui';
import './agent-access.css';

export type ConnectTab = 'agents' | 'servers';
const CONNECT_TABS: { value: ConnectTab; label: string }[] = [
  { value: 'agents', label: 'Agents using ModelAnvil' },
  { value: 'servers', label: 'MCP servers for chat' },
];

/** Settings → Connect agents, both directions: agents that drive ModelAnvil, and MCP servers ModelAnvil's chat uses. */
export function ConnectAgentsPanel({ token, initialTab = 'agents', returned, projectKey }: {
  token: string; initialTab?: ConnectTab; returned?: { connected?: string; error?: string } | null; projectKey?: string | null;
}) {
  const [tab, setTab] = useState<ConnectTab>(initialTab);
  const refs = useRef<(HTMLButtonElement | null)[]>([]);
  return <div className="agent-connect-panel">
    <TabList label="Connection direction">
      {CONNECT_TABS.map((item, index) => <Tab key={item.value} ref={element => { refs.current[index] = element; }}
        id={`connect-tab-${item.value}`} aria-controls={`connect-panel-${item.value}`} aria-selected={tab === item.value}
        tabIndex={tab === item.value ? 0 : -1} onClick={() => setTab(item.value)}
        onKeyDown={event => {
          if (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft') return;
          event.preventDefault(); const next = (index + 1) % CONNECT_TABS.length;
          setTab(CONNECT_TABS[next].value); refs.current[next]?.focus();
        }}>{item.label}</Tab>)}
    </TabList>
    <div id={`connect-panel-${tab}`} role="tabpanel" aria-labelledby={`connect-tab-${tab}`}>
      {tab === 'agents' ? <AgentConnections token={token} />
        // Servers belong to the open project; wait for it on a fresh load (the sign-in return is one).
        : projectKey ? <RemoteServers key={projectKey} token={token} returned={returned} />
        : <p role="status" className="muted">Loading project…</p>}
    </div>
  </div>;
}

/** Settings → Connect agents: the MCP address, setup snippets, and every agent connected to this workspace. */
export function AgentConnections({ token }: { token: string }) {
  const [info, setInfo] = useState<AgentAccessInfo | null>(null);
  const [grants, setGrants] = useState<AgentGrant[] | null>(null);
  const [client, setClient] = useState<AgentClientId>('claude-code');
  const [error, setError] = useState(''), [notice, setNotice] = useState('');
  const [reload, setReload] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    Promise.all([loadAgentInfo(token, controller.signal), loadAgentGrants(token, controller.signal)]).then(([value, rows]) => {
      if (controller.signal.aborted) return;
      setInfo(value); setGrants(rows); setError('');
    }).catch(e => { if (!controller.signal.aborted) { setGrants([]); setError(errorMessage(e)); } });
    return () => controller.abort();
  }, [token, reload]);
  const choice = AGENT_CLIENTS.find(item => item.id === client)!;
  const snippet = info ? choice.snippet(info.mcp_url) : '';

  return <div className="agent-connections">
    <p>Agents can drive ModelAnvil through the Model Context Protocol: browse and download models, build datasets, train, evaluate, compare and deploy. Add this server to your agent, then approve it when ModelAnvil asks you to sign in.</p>
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {notice && <Notice tone="success" role="status">{notice}</Notice>}
    <dl className="connect-apps-facts">
      <div><dt>Server address</dt><dd>{info ? <><code>{info.mcp_url}</code> <CopyResponseButton text={info.mcp_url} label="Copy server address" /></> : <span className="muted">Loading…</span>}
        <small>Sign-in uses OAuth with PKCE. Agents only get the permissions you approve.</small></dd></div>
    </dl>
    <section className="connect-apps-snippet" aria-label="Agent setup">
      <Select label="Set up" value={client} onChange={event => setClient(event.target.value as AgentClientId)}>
        {AGENT_CLIENTS.map(item => <option key={item.id} value={item.id}>{item.label}</option>)}
      </Select>
      {info && <><div className="connect-apps-snippet-heading"><p>{choice.note}</p><CopyResponseButton text={snippet} label="Copy setup" /></div>
        <pre><code>{snippet}</code></pre></>}
    </section>

    <section className="agent-connections-list" aria-labelledby="agent-connections-title">
      <div className="agent-connections-heading">
        <h3 id="agent-connections-title">Connected agents</h3>
        {grants && grants.length > 0 && <Badge>{grants.length}</Badge>}
      </div>
      {grants === null ? <p role="status" className="muted">Loading connections…</p>
        : grants.length === 0 ? <div className="agent-connections-empty">
          <span className="agent-glyph" aria-hidden="true"><PlugZap size={20} /></span>
          <div><strong>No agents connected yet</strong><p>Add the server address to your agent. The first time it calls a tool, ModelAnvil opens a sign-in page here.</p></div>
        </div>
        : <ul>{grants.map(grant => <GrantRow key={grant.id} grant={grant} token={token} info={info}
          onChanged={message => { setNotice(message); setReload(value => value + 1); }} onError={setError} />)}</ul>}
    </section>

    {info && <Disclosure summary={`Tools agents can use (${info.tools.length})`} variant="quiet">
      <div className="agent-tools">{info.scopes.map(scope => {
        const tools = info.tools.filter(tool => tool.scope === scope.name);
        return <section key={scope.name}><h4>{scope.label}</h4><ul>{tools.map(tool => <li key={tool.name}>
          <code>{tool.name}</code><span>{tool.description.split('. ')[0].replace(/\.$/, '')}.</span></li>)}</ul></section>;
      })}</div>
    </Disclosure>}
  </div>;
}

function GrantRow({ grant, token, info, onChanged, onError }: { grant: AgentGrant; token: string; info: AgentAccessInfo | null; onChanged(message: string): void; onError(message: string): void }) {
  const [busy, setBusy] = useState(false);
  const [scopes, setScopes] = useState(grant.scopes);
  const [activity, setActivity] = useState<AgentActivity[] | null>(null);
  const labels = info?.scopes ?? [];
  const writes = grant.scopes.filter(name => name !== 'modelanvil:read');
  async function save() {
    setBusy(true);
    try { await updateAgentGrant(token, grant.id, scopes); onChanged(`${grant.client.name} now has fewer permissions.`); }
    catch (e) { onError(errorMessage(e)); } finally { setBusy(false); }
  }
  async function disconnect() {
    setBusy(true);
    try { await revokeAgentGrant(token, grant.id); onChanged(`${grant.client.name} was disconnected. Its tokens stopped working immediately.`); }
    catch (e) { onError(errorMessage(e)); setBusy(false); }
  }
  function openActivity(open: boolean) {
    if (!open || activity) return;
    loadAgentActivity(token, grant.id).then(setActivity).catch(e => onError(errorMessage(e)));
  }
  return <li className="agent-grant">
    <span className="agent-glyph" aria-hidden="true"><Bot size={20} /></span>
    <div className="agent-grant-body">
      <div className="agent-grant-title">
        <strong>{grant.client.name}</strong>
        {grant.client.verified_domain && <Badge tone="success"><ShieldCheck size={12} aria-hidden="true" />{grant.client.verified_domain}</Badge>}
        <span className="muted">{grant.project ? grant.project.name : 'All projects'}</span>
      </div>
      <ul className="agent-grant-scopes" aria-label="Permissions">
        {grant.scopes.map(name => <li key={name} data-write={name !== 'modelanvil:read' || undefined}>{scopeLabel(name, labels)}</li>)}
      </ul>
      <p className="agent-grant-meta">Approved by {grant.approved_by} · {relativeTime(grant.last_used_at)} · {grant.call_count} {grant.call_count === 1 ? 'tool call' : 'tool calls'}</p>
      <div className="agent-grant-details">
        {writes.length > 0 && <Disclosure summary="Change permissions" variant="quiet">
          <div className="agent-grant-edit">
            {grant.scopes.map(name => <Checkbox key={name} label={scopeLabel(name, labels)} checked={scopes.includes(name)}
              disabled={busy || (name === 'modelanvil:read')}
              onChange={event => setScopes(current => event.target.checked ? [...current, name] : current.filter(value => value !== name))} />)}
            <Button type="button" size="sm" disabled={busy || scopes.length === grant.scopes.length} onClick={() => void save()}>Remove unchecked</Button>
          </div>
        </Disclosure>}
        <Disclosure summary="Recent changes" variant="quiet" onToggle={event => openActivity((event.target as HTMLDetailsElement).open)}>
          {activity === null ? <p className="muted">Loading…</p> : activity.length === 0 ? <p className="muted">No changes yet. Read-only tool calls are counted, not listed.</p>
            : <ol className="agent-activity">{activity.map((item, index) => <li key={index} data-result={item.result}>
              <code>{item.tool ?? item.action.replace('agent.', '')}</code><span>{item.result === 'ok' ? 'Done' : item.error || 'Failed'}</span>
              <time dateTime={item.at}>{relativeTime(item.at)}</time></li>)}</ol>}
        </Disclosure>
      </div>
    </div>
    <Button type="button" size="sm" variant="quiet" className="agent-grant-disconnect" disabled={busy} onClick={() => void disconnect()}>
      <Unplug size={15} aria-hidden="true" />Disconnect</Button>
  </li>;
}
