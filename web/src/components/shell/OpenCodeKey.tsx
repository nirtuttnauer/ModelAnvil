import { useEffect, useState } from 'react';
import { apiRequest, errorMessage } from '../../api/client';
import { Button, Notice, TextControl } from '../ui';

interface Connection { allowed: boolean; saved: boolean; needs_key_again: boolean; key_hint: string | null; covers_go: boolean }
const PATH = '/api/v1/opencode-connection/';

/** Add or remove the project's OpenCode API key. The key goes to the server once and never comes back. */
export function OpenCodeKey({ token, offline, onChange }: { token: string; offline: boolean; onChange(): void }) {
  const [connection, setConnection] = useState<Connection | null>(null);
  const [key, setKey] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    apiRequest<Connection>(PATH, token, { signal: controller.signal })
      .then(value => { if (!controller.signal.aborted) setConnection(value); })
      .catch(e => { if (!controller.signal.aborted) setError(errorMessage(e)); });
    return () => controller.abort();
  }, [token]);

  async function send(init: RequestInit, done: string) {
    setBusy(true); setError(''); setNotice('');
    try {
      setConnection(await apiRequest<Connection>(PATH, token, init));
      setNotice(done); onChange();
    } catch (e) { setError(errorMessage(e).replace(/^Validation failed\. api_key: /, '')); }
    // Kept in the page no longer than it takes to send, also when it was refused.
    finally { setKey(''); setBusy(false); }
  }
  function save(e: React.FormEvent) {
    e.preventDefault();
    void send({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ api_key: key.trim() }) },
      'Key saved. Tick the models you want under Connected models, then save the privacy settings.');
  }

  return <section aria-labelledby="opencode-key-title">
    <h4 id="opencode-key-title">OpenCode API key</h4>
    <p className="muted">Use OpenCode's paid open models, such as DeepSeek, Qwen and Kimi, on your own OpenCode account. OpenCode's free models work only through the OpenCode app on this computer.</p>
    {error && <Notice as="p" tone="error" role="alert">{error}</Notice>}
    {notice && <Notice as="p" role="status">{notice}</Notice>}
    {connection?.saved && !connection.needs_key_again
      ? <>
        <p>A key ending in <code>{connection.key_hint}</code> is saved. {connection.covers_go ? 'It covers pay-as-you-go and OpenCode Go models.' : 'It covers pay-as-you-go models.'}</p>
        {connection.covers_go && <p className="muted">OpenCode means its Go plan for coding agents, so choose pay-as-you-go models for long builds.</p>}
        <div data-ui="actions"><Button type="button" size="sm" disabled={busy} onClick={() => void send({ method: 'DELETE' }, 'Key removed from ModelAnvil. To stop it working anywhere, delete it in OpenCode too.')}>Remove key</Button></div>
      </>
      : connection && !connection.allowed ? <p>The operator of this server does not allow OpenCode keys.</p>
      : connection && <form onSubmit={save}>
        {connection.needs_key_again && <Notice as="p" tone="error">The saved key can no longer be read. Add it again.</Notice>}
        <TextControl label="API key" type="password" name="opencode-api-key" autoComplete="off" spellCheck={false} maxLength={500} value={key} disabled={busy || offline} onChange={e => setKey(e.target.value)} />
        <p className="muted">{offline ? 'This project is offline, so a key cannot be added.' : 'ModelAnvil checks the key with OpenCode, stores it encrypted for this project and never shows it again.'}</p>
        <Button disabled={busy || offline || !key.trim()}>{busy ? 'Checking the key…' : 'Save key'}</Button>
      </form>}
  </section>;
}
