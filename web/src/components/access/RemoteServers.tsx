import { useEffect, useRef, useState, type FormEvent } from 'react';
import { KeyRound, LogIn, Plus, RefreshCw, Server, ShieldCheck, Unplug } from 'lucide-react';
import { errorMessage } from '../../api/client';
import {
  REMOTE_STATUS, addRemoteServer, loadRemoteServers, relativeTime, remoteServerAction, removeRemoteServer, safeAuthorizeUrl, updateRemoteServer,
  type RemoteServer, type RemoteServerList,
} from '../../api/agent-access';
import { Badge, Button, Checkbox, Disclosure, Notice, Select, TextControl } from '../ui';
import './agent-access.css';

type AuthChoice = 'auto' | 'header' | 'none';

/** Settings → Connect agents → MCP servers: other MCP servers whose tools this project's chat can use. */
export function RemoteServers({ token, returned }: { token: string; returned?: { connected?: string; error?: string } | null }) {
  const [list, setList] = useState<RemoteServerList | null>(null);
  const [error, setError] = useState(returned?.error ?? ''), [notice, setNotice] = useState('');
  const [adding, setAdding] = useState(false);
  const [reload, setReload] = useState(0);
  const greeted = useRef(false);  // the "signed in" notice shows once, not after every later change
  useEffect(() => {
    const controller = new AbortController();
    loadRemoteServers(token, controller.signal).then(value => {
      if (controller.signal.aborted) return;
      setList(value);
      if (returned?.connected && !greeted.current) {
        greeted.current = true;
        const server = value.results.find(item => item.id === returned.connected);
        if (server) setNotice(`Signed in to ${server.name}. Choose which of its tools chat may use.`);
      }
    }).catch(e => { if (!controller.signal.aborted) setError(errorMessage(e)); });
    return () => controller.abort();
  }, [token, reload, returned?.connected]);
  const refresh = (message = '') => { setNotice(message); setError(''); setReload(value => value + 1); };
  const full = !!list && list.results.length >= list.limit;

  return <div className="agent-connections">
    <p>Give this project’s chat tools from other MCP servers, such as your issue tracker or docs search. ModelAnvil signs in for you and keeps the tokens encrypted on this server. Tools that change data ask before every call.</p>
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {notice && <Notice tone="success" role="status">{notice}</Notice>}
    {list && !list.can_manage && <Notice tone="info">Only workspace admins can connect servers. You can see what’s connected.</Notice>}

    <section className="agent-connections-list" aria-labelledby="remote-servers-title">
      <div className="agent-connections-heading">
        <h3 id="remote-servers-title">Connected servers</h3>
        {list && list.results.length > 0 && <Badge>{list.results.length}</Badge>}
        {list?.can_manage && !adding && <Button type="button" size="sm" className="remote-add-button" disabled={full} onClick={() => setAdding(true)}>
          <Plus size={15} aria-hidden="true" />Add server</Button>}
      </div>
      {adding && list && <AddServer token={token} callbackUrl={list.callback_url} onCancel={() => setAdding(false)}
        onAdded={message => { setAdding(false); refresh(message); }} />}
      {list === null ? <p role="status" className="muted">Loading servers…</p>
        : list.results.length === 0 && !adding ? <div className="agent-connections-empty">
          <span className="agent-glyph" aria-hidden="true"><Server size={20} /></span>
          <div><strong>No servers connected</strong><p>Add a server’s MCP address. If it needs sign-in, ModelAnvil opens its sign-in page and brings you back here.</p></div>
        </div>
        : <ul>{list.results.map(server => <ServerRow key={server.id} server={server} token={token} canManage={list.can_manage} toolLimit={list.tool_limit}
          onChanged={refresh} onError={setError} />)}</ul>}
      {full && <p className="muted remote-limit">A project can connect up to {list?.limit} servers.</p>}
    </section>
  </div>;
}

function AddServer({ token, callbackUrl, onCancel, onAdded }: { token: string; callbackUrl: string; onCancel(): void; onAdded(message: string): void }) {
  const [endpoint, setEndpoint] = useState(''), [name, setName] = useState('');
  const [auth, setAuth] = useState<AuthChoice>('auto');
  const [headerName, setHeaderName] = useState('Authorization'), [headerValue, setHeaderValue] = useState('');
  const [clientId, setClientId] = useState(''), [clientSecret, setClientSecret] = useState('');
  const [busy, setBusy] = useState(false), [error, setError] = useState('');
  async function submit(event: FormEvent) {
    event.preventDefault(); setBusy(true); setError('');
    try {
      const result = await addRemoteServer(token, {
        endpoint, name, auth, ...(auth === 'header' ? { header_name: headerName, header_value: headerValue } : {}),
        ...(auth === 'auto' && clientId ? { client_id: clientId, client_secret: clientSecret } : {}),
      });
      const next = result.authorize_url && safeAuthorizeUrl(result.authorize_url);
      if (next) { window.location.assign(next); return; }
      onAdded(`Connected ${result.server.name}. Choose which of its tools chat may use.`);
    } catch (e) { setError(errorMessage(e)); setBusy(false); }
  }
  return <form className="remote-add" onSubmit={event => void submit(event)} aria-label="Add an MCP server">
    <div className="remote-add-grid">
      <TextControl label="Server address" placeholder="https://mcp.example.com/mcp" value={endpoint} required type="url" autoFocus
        onChange={event => setEndpoint(event.target.value)} hint="The server’s Streamable HTTP address." />
      <TextControl label="Name (optional)" placeholder="Issue tracker" value={name} maxLength={80} onChange={event => setName(event.target.value)} />
    </div>
    <Select label="Sign-in" value={auth} onChange={event => setAuth(event.target.value as AuthChoice)}
      hint={auth === 'auto' ? 'ModelAnvil asks the server. If it needs sign-in, you’ll go to its sign-in page next.' : auth === 'header' ? 'The value is encrypted and only sent to this server.' : 'For servers that answer without a credential.'}>
      <option value="auto">Sign in if the server asks (OAuth)</option>
      <option value="header">API key or header</option>
      <option value="none">No sign-in</option>
    </Select>
    {auth === 'header' && <div className="remote-add-grid">
      <TextControl label="Header" value={headerName} onChange={event => setHeaderName(event.target.value)} required maxLength={64} />
      <TextControl label="Value" value={headerValue} onChange={event => setHeaderValue(event.target.value)} required type="password" autoComplete="off" placeholder="Bearer sk-…" />
    </div>}
    {auth === 'auto' && <Disclosure summary="Advanced: use your own client ID" variant="quiet">
      <div className="remote-add-advanced">
        <p className="muted">Only needed when the server doesn’t let apps register themselves. Register ModelAnvil there with this redirect address:</p>
        <code>{callbackUrl}</code>
        <div className="remote-add-grid">
          <TextControl label="Client ID" value={clientId} onChange={event => setClientId(event.target.value)} autoComplete="off" />
          <TextControl label="Client secret (optional)" value={clientSecret} onChange={event => setClientSecret(event.target.value)} type="password" autoComplete="off" />
        </div>
      </div>
    </Disclosure>}
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    <div className="remote-add-actions">
      <Button type="button" variant="quiet" onClick={onCancel} disabled={busy}>Cancel</Button>
      <Button type="submit" disabled={busy || !endpoint}>{busy ? 'Connecting…' : auth === 'auto' ? 'Connect' : 'Connect and check'}</Button>
    </div>
  </form>;
}

function authLine(server: RemoteServer): string {
  if (server.auth === 'oauth') return server.sign_in_server ? `Signed in through ${server.sign_in_server}` : 'Sign-in with OAuth';
  if (server.auth === 'header') return `API key in the ${server.header_name} header`;
  return 'No sign-in';
}

function ServerRow({ server, token, canManage, toolLimit, onChanged, onError }: {
  server: RemoteServer; token: string; canManage: boolean; toolLimit: number; onChanged(message: string): void; onError(message: string): void;
}) {
  const [busy, setBusy] = useState(false);
  const [chosen, setChosen] = useState(server.allowed_tools);
  useEffect(() => setChosen(server.allowed_tools), [server.allowed_tools]);
  const status = REMOTE_STATUS[server.status];
  const host = (() => { try { return new URL(server.endpoint).host; } catch { return server.endpoint; } })();
  const dirty = chosen.length !== server.allowed_tools.length || chosen.some(name => !server.allowed_tools.includes(name));
  const writes = server.tools.filter(tool => chosen.includes(tool.name) && !tool.read_only).length;
  async function run(action: () => Promise<unknown>, message: string) {
    setBusy(true);
    try { await action(); onChanged(message); } catch (e) { onError(errorMessage(e)); } finally { setBusy(false); }
  }
  async function signIn() {
    setBusy(true);
    try {
      const result = await remoteServerAction<{ authorize_url: string }>(token, server.id, 'sign-in');
      const next = safeAuthorizeUrl(result.authorize_url);
      if (next) window.location.assign(next); else throw new Error('The sign-in server returned an address ModelAnvil won’t open.');
    } catch (e) { onError(errorMessage(e)); setBusy(false); }
  }
  return <li className="agent-grant remote-server">
    <span className="agent-glyph" aria-hidden="true"><Server size={20} /></span>
    <div className="agent-grant-body">
      <div className="agent-grant-title">
        <strong>{server.name}</strong>
        <Badge tone={status.tone}>{status.label}</Badge>
        <span className="muted">{host}</span>
      </div>
      <p className="agent-grant-meta">
        {server.auth === 'oauth' ? <ShieldCheck size={13} aria-hidden="true" /> : server.auth === 'header' ? <KeyRound size={13} aria-hidden="true" /> : null}
        {authLine(server)}{server.server_info.name ? ` · ${server.server_info.name}${server.server_info.version ? ` ${server.server_info.version}` : ''}` : ''} · {server.last_used_at ? `Used ${relativeTime(server.last_used_at).toLowerCase()}` : 'Not used in chat yet'}
      </p>
      {server.last_error && server.status !== 'connected' && <p className="remote-error">{server.last_error}</p>}
      {server.status === 'connected' && <ul className="agent-grant-scopes" aria-label="Tools chat can use">
        {server.allowed_tools.length === 0 ? <li>No tools chosen yet</li>
          : server.allowed_tools.map(name => <li key={name} data-write={!server.tools.find(tool => tool.name === name)?.read_only || undefined}>{name}</li>)}
      </ul>}
      {server.tools.length > 0 && <div className="agent-grant-details">
        <Disclosure summary={`Choose tools (${server.allowed_tools.length} of ${server.tools.length})`} variant="quiet" open={server.status === 'connected' && server.allowed_tools.length === 0 || undefined}>
          <fieldset className="remote-tools" disabled={!canManage || busy}>
            <legend className="muted">Chat can use up to {toolLimit} tools from one server. Tools that change data always ask first.</legend>
            {server.tools.map(tool => <Checkbox key={tool.name} checked={chosen.includes(tool.name)}
              disabled={!chosen.includes(tool.name) && chosen.length >= toolLimit}
              onChange={event => setChosen(current => event.target.checked ? [...current, tool.name] : current.filter(value => value !== tool.name))}
              label={<span className="remote-tool-label"><code>{tool.name}</code>{!tool.read_only && <Badge tone="caution">Changes data</Badge>}</span>}
              hint={tool.description || tool.title || undefined} />)}
            {canManage && <div className="remote-tools-actions">
              <Button type="button" size="sm" disabled={busy || !dirty}
                onClick={() => void run(() => updateRemoteServer(token, server.id, { allowed_tools: chosen }), `Saved. Chat can use ${chosen.length} ${chosen.length === 1 ? 'tool' : 'tools'} from ${server.name}${writes ? `; ${writes} will ask before each call` : ''}.`)}>Save tools</Button>
              {dirty && <span className="muted">Unsaved changes</span>}
            </div>}
          </fieldset>
        </Disclosure>
      </div>}
    </div>
    {canManage && <div className="remote-server-actions">
      {server.auth === 'oauth' && server.status !== 'connected' && <Button type="button" size="sm" disabled={busy} onClick={() => void signIn()}>
        <LogIn size={15} aria-hidden="true" />Sign in</Button>}
      {server.status === 'connected' && <Button type="button" size="sm" variant="quiet" disabled={busy}
        onClick={() => void run(() => remoteServerAction(token, server.id, 'refresh'), `Checked ${server.name} for new tools.`)}>
        <RefreshCw size={15} aria-hidden="true" />Refresh tools</Button>}
      <Button type="button" size="sm" variant="quiet" disabled={busy}
        onClick={() => void run(() => removeRemoteServer(token, server.id), `Disconnected ${server.name}. ModelAnvil revoked its tokens and removed the stored credentials.`)}>
        <Unplug size={15} aria-hidden="true" />Disconnect</Button>
    </div>}
  </li>;
}
