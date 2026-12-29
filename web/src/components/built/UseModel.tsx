import { shownModel } from '../../api/model-names';
import { useEffect, useState } from 'react';
import { Notice, Section } from '../ui';
import { ConnectDetails } from '../deploy/ConnectDetails';
import { LiveChanges } from '../deploy/LiveChanges';
import { errorMessage } from '../../api/client';
import { readDeployment, type Deployment, type DeploymentHistory } from '../../api/deployments';
import type { BuiltModelDetail } from '../../api/built-models';
import { t } from '../../i18n';

/** For a live model: what an app needs to call it, and which version answers there. */
export function UseModel({ model, token, example, onChange }: { model: BuiltModelDetail; token: string; /** What the person last tried; the code asks the same. */ example: string; onChange(): void }) {
  const live = model.live!, number = (id?: string | null) => model.versions.find(version => version.model_version_id === id)?.version;
  const [deployment, setDeployment] = useState<Deployment | null>(null), [error, setError] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    readDeployment(token, live.name, controller.signal).then(next => { if (!controller.signal.aborted) { setDeployment(next); setError(''); } })
      .catch(e => { if (!controller.signal.aborted) setError(errorMessage(e)); });
    return () => controller.abort();
  }, [token, live.name, live.model_version_id]);
  const named = (entry: Pick<DeploymentHistory, 'model_version_id' | 'model_name' | 'built_version'>) => { const known = number(entry.model_version_id); return known ? t('built.version', { version: known }) : shownModel(entry); };
  const before = deployment?.history.find(entry => entry.model_version_id !== deployment.model_version_id);
  const served = model.versions.find(version => version.live);
  return <>
    <Section title={t('use.title')} description={t('use.intro')}>
      <div className="model-use"><ConnectDetails key={live.name} token={token} name={live.name} modelName={deployment ? shownModel(deployment) : model.name} request={{ ...served?.request, example: example || t('use.sample') }} /></div>
    </Section>
    <Section title={t('use.live')} description={live.version ? t('use.live.now', { version: live.version }) : undefined}>
      {error && <Notice tone="error" role="alert">{error}</Notice>}
      {deployment && <LiveChanges token={token} deployment={deployment} previous={before ? named(before) : ''} onChange={next => { setDeployment(next); onChange(); }}
        label={entry => t(`use.changed.${entry.action}`, { version: named(entry) })} />}
    </Section>
  </>;
}
