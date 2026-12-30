/** What several parts of the app read. Add one here when a second part needs the same thing. */
import { loadActiveJobs } from './active-jobs.ts';
import { apiPage, apiRequest } from './client.ts';
import type { GuidedOptions } from './guided-training.ts';
import type { ImprovementTraining, OverviewEvaluation } from './improvement.ts';
import type { LocalModel } from './inference.ts';
import { listBuilds } from './model-builds.ts';
import { allResources } from './resources.ts';
import { shared } from './shared-data.ts';
import { loadSystemSample } from './system-monitor.ts';

export const buildsRead = (token: string) => shared(token, 'model-builds', signal => listBuilds(token, signal));
export const jobsRead = (token: string) => shared(token, 'active-jobs', signal => loadActiveJobs(token, signal));
export const trainingOptionsRead = (token: string) => shared(token, 'fine-tuning-options', signal => apiRequest<GuidedOptions>('/api/v1/fine-tuning/options/', token, { signal }));
export const chatModelsRead = (token: string) => shared(token, 'inference-models', signal => apiRequest<{ data: LocalModel[] }>('/api/v1/inference/models/', token, { signal }).then(value => value.data));
/** The newest page of each, not the whole list. */
export const recentTrainingRead = (token: string) => shared(token, 'recent-training-runs', signal => apiPage<ImprovementTraining>('/api/v1/training-runs/', token, signal).then(page => page.results));
export const recentEvaluationsRead = (token: string) => shared(token, 'recent-evaluation-runs', signal => apiPage<OverviewEvaluation>('/api/v1/evaluation-runs/', token, signal).then(page => page.results));
export const systemSampleRead = (token: string) => shared(token, 'system-sample', signal => loadSystemSample(token, signal), 'computer');
/** Every row of a list, by its address. */
export const listRead = <T>(token: string, path: string) => shared(token, path, signal => allResources<T>(path, token, signal));
