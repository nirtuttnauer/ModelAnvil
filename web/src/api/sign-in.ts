import { apiRequest, ApiRequestError } from './client.ts';

/**
 * What the page remembers about its sign-in. It opens nothing by itself: `session` for an account, `key:<workspace>` for a
 * connected API key. The credential is in a cookie that page scripts cannot read (modelanvil/identity/browser_keys.py).
 */
const STORED = 'modelanvil_token';
/** Written by desktop versions before 0.5. */
const OLD_DESKTOP = 'modelanvil_desktop_token';

const opensNothing = (token: string) => token === 'session' || token.startsWith('key:');

/** A tab keeps its own choice through a reload. A new tab starts with the latest choice of any tab. */
function remember(name: string, value: string): void {
  for (const storage of [sessionStorage, localStorage]) if (value) storage.setItem(name, value); else storage.removeItem(name);
}

export function rememberSignIn(token: string): void {
  if (token && !opensNothing(token)) throw new Error('An API key must not be stored in the browser.');
  remember(STORED, token);
}

const PROJECT = 'modelanvil_active_project';
export const rememberProject = (id: string) => remember(PROJECT, id);
/** This tab's project, which stays its own from now on. */
export function rememberedProject(): string | null {
  const id = sessionStorage.getItem(PROJECT) ?? localStorage.getItem(PROJECT);
  if (id) sessionStorage.setItem(PROJECT, id);
  return id;
}

/** The remembered sign-in, or '' when there is none or an older version left a key to exchange. */
export function rememberedSignIn(): string {
  const stored = localStorage.getItem(STORED) ?? '';
  if (!opensNothing(stored)) return '';  // nobody signed in, or another tab signed out
  const own = sessionStorage.getItem(STORED) ?? '';
  const token = opensNothing(own) ? own : stored;
  sessionStorage.setItem(STORED, token);
  return token;
}

/** What to use when this tab's workspace was disconnected in another tab: the latest choice of any tab, or ''. */
export function otherSignIn(refused: string): string {
  const stored = localStorage.getItem(STORED) ?? '';
  if (!opensNothing(stored) || stored === refused) return '';
  sessionStorage.setItem(STORED, stored);
  return stored;
}

export interface ConnectedWorkspace { token: string; tenant_id: string; name: string }
/** Every workspace that this browser can open without asking for a key again. */
export async function connectedWorkspaces(signal?: AbortSignal): Promise<ConnectedWorkspace[]> {
  const response = await fetch('/api/v1/accounts/status/', { signal });
  return response.ok ? (await response.json() as { workspaces?: ConnectedWorkspace[] }).workspaces ?? [] : [];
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
