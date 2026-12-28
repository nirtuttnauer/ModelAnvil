import { useCallback, useEffect, useState } from 'react';
import { apiRequest, errorMessage } from '../../api/client';
import type { GuidedOptions } from '../../api/guided-training';
import type { LocalModel } from '../../api/inference';
import { listBuilds, isActive, type BuildSummary } from '../../api/model-builds';
import { guideBuild, guideState, hasWriter } from '../../api/first-run';

const SETUP_MS = 3000, BUILD_MS = 10_000;

/** What the server knows about someone's way to a first model. Home and Get Started read the same thing, so they show the same step. */
export function useGuide(token: string, refreshKey: number, again = false) {
  const [options, setOptions] = useState<GuidedOptions | null>(null);
  const [models, setModels] = useState<LocalModel[] | null>(null);
  const [builds, setBuilds] = useState<BuildSummary[] | null>(null);
  const [errors, setErrors] = useState({ options: '', models: '', builds: '' });

  const read = useCallback(async <T,>(key: keyof typeof errors, request: Promise<T>, apply: (value: T) => void, signal?: AbortSignal) => {
    let message = '';
    try { const value = await request; if (signal?.aborted) return; apply(value); }
    catch (e) { if (signal?.aborted) return; message = errorMessage(e); }
    setErrors(current => current[key] === message ? current : { ...current, [key]: message });
  }, []);
  const loadModels = useCallback((signal?: AbortSignal) =>
    read('models', apiRequest<{ data: LocalModel[] }>('/api/v1/inference/models/', token, { signal }), value => setModels(value.data), signal), [read, token]);

  const { step, state } = guideState({ computerReady: !!options?.compute.available, canWrite: hasWriter(models ?? []), builds: builds ?? [], again });
  // Setting up is watched closely, a build now and then, and nothing once there is nothing to wait for.
  const wait = errors.builds || step === 'computer' || step === 'model' ? SETUP_MS : builds?.some(build => isActive(build.status)) ? BUILD_MS : 0;
  useEffect(() => {
    const controller = new AbortController(), { signal } = controller;
    let timer = 0;
    const load = async () => {
      if (document.visibilityState === 'visible') await Promise.all([
        read('options', apiRequest<GuidedOptions>('/api/v1/fine-tuning/options/', token, { signal }), setOptions, signal),
        loadModels(signal), read('builds', listBuilds(token, signal), setBuilds, signal)]);
      if (!signal.aborted && wait) timer = window.setTimeout(load, wait);
    };
    void load();
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [token, refreshKey, wait, read, loadModels]);

  /** Add a build that was just started here, before the next reading. */
  const started = useCallback((build: BuildSummary) => setBuilds(current => [build, ...(current ?? []).filter(item => item.build_id !== build.build_id)]), []);
  return { step, state, build: again ? null : guideBuild(builds ?? []), options, models, errors, loadModels, started,
    /** Until the builds are known, a step could be shown to someone who is long past it. */
    loading: builds === null || (!again && !builds.length && ((!options && !errors.options) || (!models && !errors.models))) };
}
