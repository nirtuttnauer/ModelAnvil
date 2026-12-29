import { useCallback } from 'react';
import { errorMessage } from '../../api/client';
import type { TokenizerVersion } from '../../api/resources';
import { listRead, trainingOptionsRead } from '../../api/shared-reads';
import { setupReadiness, type SetupBudget, type SetupDataset, type SetupModel, type SetupPool, type SetupReadinessState, type SetupRunner, type SetupWorker } from '../../api/setup-readiness';
import { useShared } from '../shared/useShared';

/** The one client-side readiness computation, shared by Overview and Training. */
export function useSetupReadiness(token: string) {
  const datasets = useShared(listRead<SetupDataset>(token, '/api/v1/dataset-revisions/'));
  const tokenizers = useShared(listRead<TokenizerVersion>(token, '/api/v1/tokenizers/'));
  const models = useShared(listRead<SetupModel>(token, '/api/v1/model-versions/'));
  const pools = useShared(listRead<SetupPool>(token, '/api/v1/worker-pools/'));
  const budgets = useShared(listRead<SetupBudget>(token, '/api/v1/budget-policies/'));
  const workers = useShared(listRead<SetupWorker>(token, '/api/v1/worker-inventory/'));
  const runners = useShared(listRead<SetupRunner>(token, '/api/v1/runner-manifests/'));
  const options = useShared(trainingOptionsRead(token));

  const lists = [datasets, tokenizers, models, pools, budgets, workers, runners];
  const loading = !!token.trim() && [...lists, options].some(read => read.isPending);
  const failure = loading ? undefined : lists.find(read => read.error)?.error;
  const state: SetupReadinessState | null = loading || !token.trim() ? null : {
    hasConnection: lists.some(read => read.isSuccess),
    compute: options.data ? { available: options.data.compute.available, message: options.data.compute.message } : null,
    ...setupReadiness({
      datasets: datasets.data ?? [], tokenizers: tokenizers.data ?? [], models: models.data ?? [], pools: pools.data ?? [],
      budgets: budgets.data ?? [], workers: workers.data ?? [], runners: runners.data ?? [],
    }),
  };
  const again = [...lists, options].map(read => read.refetch);
  const reload = useCallback(() => { for (const refetch of again) void refetch(); }, again);
  return { state, loading, error: failure ? `Some prerequisites could not be verified. ${errorMessage(failure)}` : null, reload };
}
