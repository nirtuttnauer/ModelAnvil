import { apiRequest, ApiRequestError } from './client.ts';

/**
 * What the page remembers about its sign-in. It opens nothing by itself: `session` for an account, `key:<workspace>` for a
 * connected API key. The credential is in a cookie that page scripts cannot read (modelanvil/identity/browser_keys.py).
 */
const STORED = 'modelanvil_token';
/** Written by desktop versions before 0.5. */
const OLD_DESKTOP = 'modelanvil_desktop_token';

const opensNothing = (token: string) => token === 'session' || token.startsWith('key:');

export function rememberSignIn(token: string): void {
  if (token && !opensNothing(token)) throw new Error('An API key must not be stored in the browser.');
  if (token) localStorage.setItem(STORED, token); else localStorage.removeItem(STORED);
}

/** The remembered sign-in, or '' when there is none or an older version left a key to exchange. */
export function rememberedSignIn(): string {
  const stored = localStorage.getItem(STORED) ?? '';
  return opensNothing(stored) ? stored : '';
}

/** Hand an API key to the server, which keeps it in the protected cookie. */
export async function connectKey(key: string, signal?: AbortSignal): Promise<string> {
  return (await apiRequest<{ token: string }>('/api/v1/accounts/key/', key, { method: 'POST', body: '{}', signal }, 'organization')).token;
}

/**
 * Who is signed in when the page remembers nobody: after an update from a version that stored the key, and in the desktop
 * app's own window. A stored key is removed once the server has it or refuses it, and kept while the server does not answer.
 */
export async function resumeSignIn(signal?: AbortSignal): Promise<string> {
  const stored = localStorage.getItem(STORED) ?? '';
  let token = '';
  if (stored && !opensNothing(stored)) {
    try { token = await connectKey(stored, signal); }
    catch (error) { if (!(error instanceof ApiRequestError) || error.status >= 500 || error.status === 429) throw error; }
  }
  if (!token) {
    const response = await fetch('/api/v1/accounts/status/', { signal });
    if (!response.ok) throw new Error('ModelAnvil is not available.');
    token = (await response.json() as { token?: string | null }).token ?? '';
  }
  localStorage.removeItem(OLD_DESKTOP);
  rememberSignIn(token);
  return token;
}
