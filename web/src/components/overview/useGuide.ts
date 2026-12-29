import { useCallback } from 'react';
import { errorMessage } from '../../api/client';
import { isActive, type BuildSummary } from '../../api/model-builds';
import { guideBuild, guideState, hasWriter } from '../../api/first-run';
import { sharedData } from '../../api/shared-data';
import { buildsRead, chatModelsRead, trainingOptionsRead } from '../../api/shared-reads';
import { useShared } from '../shared/useShared';

const BUILD_MS = 10_000;
const message = (error: Error | null) => error ? errorMessage(error) : '';

/**
 * What the server knows about someone's way to a first model. Home and Get Started read the same thing, so they show the same step.
 * `setupMs` is how often to look while the computer or a model is being set up: closely where the setup runs, less so elsewhere.
 */
export function useGuide(token: string, { again = false, setupMs = 3000 }: { again?: boolean; setupMs?: number } = {}) {
  // Every read below answers the question of how far the person is, so they share one pace, worked out from the latest answers.
  const pace = () => {
    const builds = sharedData.getQueryData(buildsRead(token).queryKey) ?? [];
    const { step } = guideState({
      computerReady: !!sharedData.getQueryData(trainingOptionsRead(token).queryKey)?.compute.available,
      canWrite: hasWriter(sharedData.getQueryData(chatModelsRead(token).queryKey) ?? []), builds, again,
    });
    // Setting up is watched closely, a build now and then, and nothing once there is nothing to wait for.
    return sharedData.getQueryState(buildsRead(token).queryKey)?.error || step === 'computer' || step === 'model' ? setupMs : builds.some(build => isActive(build.status)) ? BUILD_MS : false;
  };
  const optionsRead = useShared({ ...trainingOptionsRead(token), refetchInterval: pace });
  const modelsRead = useShared({ ...chatModelsRead(token), refetchInterval: pace });
  const buildsState = useShared({ ...buildsRead(token), refetchInterval: pace });
  const options = optionsRead.data ?? null, models = modelsRead.data ?? null, builds = buildsState.data ?? null;
  const errors = { options: message(optionsRead.error), models: message(modelsRead.error), builds: message(buildsState.error) };
  const { step, state } = guideState({ computerReady: !!options?.compute.available, canWrite: hasWriter(models ?? []), builds: builds ?? [], again });

  const { refetch } = modelsRead;
  const loadModels = useCallback(async () => { await refetch(); }, [refetch]);
  /** Add a build that was just started here, before the next reading. */
  const started = useCallback((build: BuildSummary) => {
    sharedData.setQueryData(buildsRead(token).queryKey, (current: BuildSummary[] | undefined) => [build, ...(current ?? []).filter(item => item.build_id !== build.build_id)]);
  }, [token]);
  return { step, state, build: again ? null : guideBuild(builds ?? []), options, models, errors, loadModels, started,
    /** Until the builds are known, a step could be shown to someone who is long past it. */
    loading: builds === null || (!again && !builds.length && ((!options && !errors.options) || (!models && !errors.models))) };
}
