/** A project's Hugging Face account, and reading any Hub link or owner/model ID a person pastes. */
import { t } from '../i18n/index.ts';

export interface HubConnection {
  connected: boolean;
  source: 'environment' | 'project' | null;
  username: string | null;
  organizations: string[];
  token_name: string | null;
  token_role: string | null;
  token_hint: string | null;
  verified_at: string | null;
  needs_reconnect: boolean;
  can_manage: boolean;
}

export const HUB_CONNECTION_PATH = '/api/v1/hub-connection/';
export const HUB_TOKENS_URL = 'https://huggingface.co/settings/tokens';

const NAME = /^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9])?$/;
const HOSTS = new Set(['huggingface.co', 'www.huggingface.co', 'hf.co']);
const NOT_MODELS = new Set(['datasets', 'spaces', 'docs', 'blog', 'settings', 'organizations', 'papers', 'collections', 'models', 'join', 'login', 'pricing', 'tasks']);

export type HubReference = { kind: 'model'; repoId: string } | { kind: 'dataset' | 'space'; repoId: string } | null;

/**
 * What a pasted value points at. Accepts https://huggingface.co/owner/name (with /tree/, /blob/ or ?query suffixes),
 * hf.co links, hf://owner/name and plain owner/name. Plain words return null so they are searched instead.
 */
export function parseHubReference(input: string): HubReference {
  const text = input.trim();
  if (!text || text.length > 300 || /\s/.test(text)) return null;
  let path: string;
  if (/^hf:\/\//i.test(text)) path = text.slice(5);
  else if (/^(https?:\/\/)?(www\.)?(huggingface\.co|hf\.co)\//i.test(text)) {
    let url: URL;
    try { url = new URL(/^https?:/i.test(text) ? text : `https://${text}`); } catch { return null; }
    if (!HOSTS.has(url.hostname.toLowerCase())) return null;
    path = url.pathname;
  } else if (/^[^/]+\/[^/]+$/.test(text)) path = text;
  else return null;
  const parts = path.split('/').filter(Boolean).map(part => { try { return decodeURIComponent(part); } catch { return part; } });
  let kind: 'model' | 'dataset' | 'space' = 'model';
  if (parts[0] === 'datasets' || parts[0] === 'spaces') { kind = parts[0] === 'datasets' ? 'dataset' : 'space'; parts.shift(); }
  else if (NOT_MODELS.has(parts[0]?.toLowerCase())) return null;
  const [owner, name] = parts;
  if (!owner || !name || !NAME.test(owner) || !NAME.test(name) || name.includes('..') || owner.includes('..')) return null;
  return { kind, repoId: `${owner}/${name}` } as HubReference;
}

/** The sentence under the hub search: who is connected and what that unlocks. */
export function connectionSummary(connection: HubConnection | null): string {
  if (!connection) return t('hubacct.checking');
  if (connection.needs_reconnect) return t('hubacct.reconnect');
  if (!connection.connected) return t('hubacct.public');
  const who = connection.username ? `@${connection.username}` : t('hubacct.yourAccount');
  if (connection.source === 'environment') return t('hubacct.environment', { who });
  const orgs = connection.organizations;
  const scope = orgs.length === 0 ? t('hubacct.yourAccount') : orgs.length === 1 ? t('hubacct.accountAnd', { org: orgs[0] }) : t('hubacct.accountAndOrgs', { count: String(orgs.length) });
  return t('hubacct.connected', { who, scope });
}

/** Token text checks the server repeats, so a typo is caught before any network call. */
export function tokenProblem(token: string): string {
  const text = token.trim();
  if (!text) return t('hubacct.paste');
  if (!text.startsWith('hf_')) return t('hubacct.prefix');
  if (/\s/.test(text) || text.length < 8 || text.length > 200) return t('hubacct.incomplete');
  return '';
}

export const ACCOUNT_MODELS_PATH = '/api/v1/hub-connection/models/';

/** Owner filter for "Your models": everyone first, then owners in the account's order with how many models each has. */
export function ownerOptions(owners: string[], rows: { owner?: string }[]): { value: string; label: string }[] {
  const count = (owner: string) => rows.filter(row => row.owner === owner).length;
  return [{ value: '', label: `All (${rows.length})` }, ...owners.filter(owner => count(owner) > 0).map(owner => ({ value: owner, label: `${owner} (${count(owner)})` }))];
}
