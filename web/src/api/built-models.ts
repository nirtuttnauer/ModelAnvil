/** Models people built: each has its versions, the test in use and what apps get (docs/decisions/005-one-home-for-each-model.md). */
import { apiRequest } from './client.ts';
import { isActive, type BuildEvaluation, type BuildStatus } from './model-builds.ts';

/** A fixed blind test. Two versions were tested on the same questions only when the digests are equal. */
export type TestUsed = { id: string; name: string; version: number; cases: number; digest: string };
export type BuiltVersion = {
  build_id: string; version: number; status: BuildStatus; step: string; error: string; live: boolean;
  created_at: string; started_at: string | null; finished_at: string | null;
  model_version_id: string | null; training_run: string | null; dataset_revision: number | null; test_version: TestUsed | null;
  /** The blind-test result; missing in lists for versions that are neither the current nor the newest one. */ evaluation?: BuildEvaluation | null;
  /** Only on one model's page: the exact examples it learned from, or null when they are gone. */ dataset_version?: { id: string; name: string; version: number } | null;
  /** Only on one model's page, for a finished version: how its blind test asked it. */ request?: { max_tokens: number; temperature: number } | null;
};
/** What apps get. `version` is null when someone pointed the name at a model that is not one of these versions. */
export type LiveState = { deployment_id: string; name: string; version: number | null; model_version_id: string; model_name: string; since: string | null;
  previous: { version: number | null; model_version_id: string } | null };
export type BuiltModel = {
  model_id: string; name: string; /** The name apps call. A rename leaves it alone. */ app_name: string; task: string | null; created_at: string; updated_at: string;
  versions_count: number; live: LiveState | null; test_version: TestUsed | null;
  /** The live version, or else the newest finished one. */ current: BuiltVersion | null; latest: BuiltVersion | null;
  /** Models with the same name and job, which a person may have meant as versions of this one. */ same_name: { model_id: string; name: string; created_at: string }[];
};
/** Who made a change. `name` is empty for a person who has not set one; the whole value is null when nobody was recorded. */
export type Who = { kind: 'person' | 'key' | 'automatic'; name: string; agent: string } | null;
/** One of this model's versions by its number, another model by its name, or neither when it was deleted. */ export type Which = { version: number | null; name: string | null; deleted?: boolean };
export type Outcome = BuildEvaluation['outcome'];
export type TimelineEntry = { at: string } & (
  | { kind: 'created'; who: Who }
  | { kind: 'made'; version: number; examples: number | null; examples_added: number; corrections: number; test: { name: string; version: number } | null; score: { passed: number; cases: number } | null;
      /** An earlier version's score, only when both answered the same frozen test. */ compared: { version: number; passed: number } | null; test_changed: 'yes' | 'unknown' | null }
  | { kind: 'live'; how: 'deploy' | 'rollback' | 'canary' | 'start'; who: Who; from: Which | null;
      why: { code: 'chosen' | 'passed' | 'unproven' | 'compared' | 'rollback' | 'trial' | 'improved' | 'start'; outcome?: Outcome | null; against?: number | null };
      /** Only for a version that was made from corrected answers, in counts. */ learned?: { examples: number | null; corrections: number; scores: { after: number; base: number; cases: number | null } | null } } & Which);
export type BuiltModelDetail = BuiltModel & { description: string; labels: string[]; versions: BuiltVersion[]; /** Newest first. The last one always says when the model was started. */ timeline: TimelineEntry[];
  /** The newest finished version, while a person still has to choose whether apps get it. */ waiting_version: number | null };

const path = (id: string) => `/api/v1/built-models/${encodeURIComponent(id)}/`;
export function listBuiltModels(token: string, signal?: AbortSignal) {
  return apiRequest<{ results: BuiltModel[]; more_available: boolean }>('/api/v1/built-models/', token, { signal });
}
export function readBuiltModel(token: string, id: string, signal?: AbortSignal) {
  return apiRequest<BuiltModelDetail>(path(id), token, { signal });
}
/** Change what people call the model. The name apps call, and files that were already made, stay as they are. */
export function renameBuiltModel(token: string, id: string, name: string) {
  return apiRequest<BuiltModelDetail>(path(id), token, { method: 'PATCH', body: JSON.stringify({ name }) });
}
/** Make every version of `other` a version of this model. A person asks for this; nothing joins by itself. */
export function joinBuiltModel(token: string, id: string, other: string) {
  return apiRequest<BuiltModelDetail>(`${path(id)}join/`, token, { method: 'POST', body: JSON.stringify({ model: other }) });
}

/** The address of a model, and of one of its versions. */
export const modelHash = (id: string, version?: number | null) => `#model/${encodeURIComponent(id)}${version ? `?version=${version}` : ''}`;
export type ModelRoute = { model: string; version: number | null } | { build: string };
const UUID = /^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i;
/** `#model/<id>?version=2`, or `#model?build=<id>` for a link that only knows the build. */
export function parseModelRoute(hash: string): ModelRoute | null {
  const [address, query = ''] = hash.replace(/^#/, '').split('?');
  const [head, id, ...rest] = address.split('/'), search = new URLSearchParams(query);
  if (head !== 'model' || rest.length) return null;
  if (!id) { const build = search.get('build') ?? ''; return UUID.test(build) ? { build } : null; }
  const version = Number(search.get('version'));
  return UUID.test(id) ? { model: id, version: Number.isInteger(version) && version > 0 ? version : null } : null;
}

/** The version to open when the address names none: one that is being built or waits for someone, else the live one, the newest finished one, the newest one. */
export function startingVersion(model: Pick<BuiltModelDetail, 'versions'>): BuiltVersion | null {
  const [newest] = model.versions;
  if (!newest || isActive(newest.status)) return newest ?? null;
  return model.versions.find(item => item.live) ?? model.versions.find(item => item.status === 'completed') ?? newest;
}
/** How a whole model stands, for badges. A live model stays live next to a newer version that waits, is being built or stopped. */
export type ModelState = 'live' | 'waiting' | 'building' | 'ready' | 'stopped' | 'cancelled';
export function modelStates(model: Pick<BuiltModel, 'live' | 'current' | 'latest'>): ModelState[] {
  const next: ModelState[] = !model.latest || !isActive(model.latest.status) ? [] : [model.latest.status === 'waiting' ? 'waiting' : 'building'];
  if (model.live) return ['live', ...next];
  if (next.length) return next;
  if (model.current) return ['ready'];
  return [model.latest?.status === 'cancelled' ? 'cancelled' : 'stopped'];
}
