import { apiRequest } from './client.ts';

export interface AgentScope { name: string; label: string; description: string; requested: boolean; allowed: boolean; role: string }
export interface AgentClientView { name: string; client_id: string; verified_domain: string | null; client_uri: string; redirect_host: string }
export interface AgentRequest {
  client: AgentClientView; scopes: AgentScope[]; projects: { id: string; name: string }[];
  any_project_allowed: boolean; role: string; expires_at: string;
}
export interface AgentGrant {
  id: string; client: AgentClientView; project: { id: string; name: string } | null; scopes: string[]; role: string;
  approved_by: string; mine: boolean; status: 'active' | 'revoked'; call_count: number; last_used_at: string | null; created_at: string; revoked_at: string | null;
}
export interface AgentTool { name: string; title: string; scope: string; description: string; read_only: boolean; destructive: boolean }
export interface AgentAccessInfo { mcp_url: string; authorization_server: string; scopes: AgentScope[]; tools: AgentTool[] }
export interface AgentActivity { action: string; tool: string | null; result: string; error: string | null; at: string }

const BASE = '/api/v1/agent-access';
// Organization scope: connections and consent are not tied to the project picker.
const org = 'organization' as const;

export const PENDING_KEY = 'modelanvil_agent_request';

/** The sign-in request id from `#authorize-agent?request=…`, or null. */
export function agentRequestFromHash(hash: string): string | null {
  const [route, query = ''] = hash.replace(/^#/, '').split('?');
  if (route !== 'authorize-agent') return null;
  const value = new URLSearchParams(query).get('request');
  return value && /^[A-Za-z0-9_-]{20,64}$/.test(value) ? value : null;
}

export const loadAgentRequest = (token: string, handle: string, signal?: AbortSignal) =>
  apiRequest<AgentRequest>(`${BASE}/requests/${encodeURIComponent(handle)}/`, token, { signal }, org);

export const decideAgentRequest = (token: string, handle: string, decision: 'approve' | 'deny', body: { scopes?: string[]; project_id?: string | null } = {}) =>
  apiRequest<{ redirect_to: string }>(`${BASE}/requests/${encodeURIComponent(handle)}/${decision}/`, token, { method: 'POST', body: JSON.stringify(body) }, org);

export const loadAgentInfo = (token: string, signal?: AbortSignal) => apiRequest<AgentAccessInfo>(`${BASE}/`, token, { signal }, org);

export const loadAgentGrants = (token: string, signal?: AbortSignal) =>
  apiRequest<{ results: AgentGrant[] }>(`${BASE}/grants/`, token, { signal }, org).then(value => value.results);

export const updateAgentGrant = (token: string, id: string, scopes: string[]) =>
  apiRequest<AgentGrant>(`${BASE}/grants/${id}/`, token, { method: 'PATCH', body: JSON.stringify({ scopes }) }, org);

export const revokeAgentGrant = (token: string, id: string) => apiRequest<void>(`${BASE}/grants/${id}/`, token, { method: 'DELETE' }, org);

export const loadAgentActivity = (token: string, id: string, signal?: AbortSignal) =>
  apiRequest<{ results: AgentActivity[] }>(`${BASE}/grants/${id}/activity/`, token, { signal }, org).then(value => value.results);

/** Ready-to-paste setup for agents that speak MCP over HTTP. */
export const AGENT_CLIENTS = [
  { id: 'claude-code', label: 'Claude Code', note: 'Run in a terminal, then type /mcp to sign in.', snippet: (url: string) => `claude mcp add --transport http modelanvil ${url}` },
  { id: 'json', label: 'Any MCP client (JSON)', note: 'Add to the client’s MCP servers file. It opens ModelAnvil to sign in.', snippet: (url: string) => JSON.stringify({ mcpServers: { modelanvil: { type: 'http', url } } }, null, 2) },
  { id: 'vscode', label: 'VS Code', note: 'Save as .vscode/mcp.json in your workspace.', snippet: (url: string) => JSON.stringify({ servers: { modelanvil: { type: 'http', url } } }, null, 2) },
  { id: 'api-key', label: 'API key (no sign-in)', note: 'For scripts and agents without OAuth. The key’s role limits what tools can do.', snippet: (url: string) => `curl -s ${url} \\\n  -H 'Authorization: Bearer <your mkv_ key>' \\\n  -H 'Content-Type: application/json' -H 'MCP-Protocol-Version: 2025-11-25' \\\n  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'` },
] as const;
export type AgentClientId = typeof AGENT_CLIENTS[number]['id'];

export function scopeLabel(name: string, scopes: AgentScope[]): string {
  return scopes.find(scope => scope.name === name)?.label ?? name;
}

/** "3 min ago" style time for last use. */
export function relativeTime(value: string | null, now = Date.now()): string {
  if (!value) return 'Never used';
  const seconds = Math.max(0, Math.round((now - Date.parse(value)) / 1000));
  if (seconds < 60) return 'Just now';
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours} h ago`;
  return `${Math.round(hours / 24)} d ago`;
}
