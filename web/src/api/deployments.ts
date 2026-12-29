import { shownModel, shownRevision, type BuiltVersionName } from './model-names.ts';
import { apiRequest } from './client.ts';
import { connectionSnippet, type ConnectApp, type SampleRequest } from './connect-apps.ts';

/** A stable model name apps call on the chat API; redeploying points it at a newer version. */
export interface DeploymentHistory { model_version_id: string; model_name: string; built_version?: BuiltVersionName | null; revision_no: number; action: 'deploy' | 'settings' | 'rollback' | 'canary'; actor: string; at: string;
  /** Set when a person deployed a model whose blind test had not shown it to be better: that outcome. */ chosen_by?: 'person'; unproven?: 'worse' | 'no_clear_difference' | 'too_few_cases' }
export interface Deployment {
  deployment_id: string; name: string; model: string; model_version_id: string; model_version: number; model_name: string; built_version?: BuiltVersionName | null; revision_no: number;
  system_prompt: string; temperature: number | null; max_tokens: number | null; history: DeploymentHistory[]; can_roll_back: boolean;
  /** Empty, cut-off and looping replies go to the failure inbox. */ catch_failures?: boolean;
  /** Present only when canary rollouts are on: the running canary, or null. */ canary?: import('./canary.ts').Canary | null;
  created_at: string; updated_at: string;
}
export interface DeployInput { name: string; model_version: string; system_prompt?: string; max_tokens?: number; temperature?: number | null }

const NAME = /^[a-z0-9](?:[a-z0-9-]{0,46}[a-z0-9])?$/;
const UUID_LIKE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

/** Problem with a deployment name, or '' when it is valid. Mirrors the server rule. */
export function nameProblem(name: string): string {
  if (!name) return 'Name the deployment.';
  if (UUID_LIKE.test(name)) return 'Pick a name that is not a model ID.';
  if (!NAME.test(name)) return 'Use lowercase letters, digits and dashes (up to 48), starting and ending with a letter or digit.';
  return '';
}

export function suggestedName(label: string): string {
  const slug = (label || '').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 48).replace(/-+$/, '');
  return slug || 'my-model';
}

export function listDeployments(token: string, signal?: AbortSignal) {
  return apiRequest<{ results: Deployment[] }>('/api/v1/deployments/', token, { signal }).then(value => value.results);
}
export function readDeployment(token: string, name: string, signal?: AbortSignal) {
  return apiRequest<Deployment>(`/api/v1/deployments/${encodeURIComponent(name)}/`, token, { signal });
}
export function deployModel(token: string, input: DeployInput) {
  const body: Record<string, unknown> = { name: input.name, model_version: input.model_version };
  if (input.system_prompt?.trim()) body.system_prompt = input.system_prompt.trim();
  if (input.max_tokens) body.max_tokens = input.max_tokens;
  if (typeof input.temperature === 'number') body.temperature = input.temperature;
  return apiRequest<Deployment>('/api/v1/deployments/', token, { method: 'POST', body: JSON.stringify(body) });
}
export function rollbackDeployment(token: string, name: string) {
  return apiRequest<Deployment>(`/api/v1/deployments/${encodeURIComponent(name)}/rollback/`, token, { method: 'POST' });
}
export function removeDeployment(token: string, name: string) {
  return apiRequest<void>(`/api/v1/deployments/${encodeURIComponent(name)}/`, token, { method: 'DELETE' });
}

/** What pressing Deploy will do with this name. */
export function deployIntent(existing: Deployment | undefined, modelVersionId: string): { label: string; detail: string } {
  if (!existing) return { label: 'Deploy', detail: 'Creates the name. Apps can call it right away.' };
  if (existing.model_version_id === modelVersionId) return { label: 'Save settings', detail: `This model is already live as ${existing.name}.` };
  return { label: existing.built_version ? `Replace version ${existing.built_version.version}` : `Replace v${existing.revision_no}`, detail: `${existing.name} serves ${shownRevision(existing, ' v')} now. Apps switch to this model on their next request, and you can roll back.` };
}

export function deploymentSnippet(app: Extract<ConnectApp, 'curl' | 'python'>, baseUrl: string, deployment: Pick<Deployment, 'name' | 'model_name' | 'built_version'>, key?: string, request?: SampleRequest) {
  return connectionSnippet(app, { baseUrl, model: { id: deployment.name, name: shownModel(deployment) }, key, request });
}

const UNPROVEN = { worse: 'the blind test found it worse than the base model', no_clear_difference: 'the blind test found no clear difference', too_few_cases: 'the blind test had too few cases to tell' };

export function historyLabel(entry: DeploymentHistory): string {
  const verb = entry.action === 'rollback' ? 'Rolled back to' : entry.action === 'settings' ? 'Updated settings for'
    : entry.action === 'canary' ? 'Promoted after a canary:' : 'Deployed';
  return `${verb} ${shownRevision(entry, ' v')}${entry.unproven ? `, chosen by a person: ${UNPROVEN[entry.unproven]}` : ''}`;
}
