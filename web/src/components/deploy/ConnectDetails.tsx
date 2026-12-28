import { useState } from 'react';
import { KeyRound } from 'lucide-react';
import { errorMessage, getActiveProjectId } from '../../api/client';
import { createAppKey, inferenceBaseUrl, onlyThisComputer, type CreatedKey, type SampleRequest } from '../../api/connect-apps';
import { deploymentSnippet } from '../../api/deployments';
import { CopyResponseButton } from '../shared/MarkdownResponse';
import { t } from '../../i18n';
import { Button, CommandLine, Notice, SegmentedControl } from '../ui';
import './deploy-model.css';

type Snippet = 'curl' | 'python';

/**
 * What an app needs to call a live model: address, name, key and a request to copy. A key's secret is shown once, so making
 * one is its own step; it stays in this component's memory only and is gone when the page closes.
 */
export function ConnectDetails({ token, name, modelName, request }: { token: string; name: string; modelName: string; request?: SampleRequest }) {
  const [key, setKey] = useState<CreatedKey | null>(null), [snippet, setSnippet] = useState<Snippet>('python');
  const [busy, setBusy] = useState(false), [error, setError] = useState('');
  const project = getActiveProjectId(), origin = window.location.origin, baseUrl = inferenceBaseUrl(origin);
  async function createKey() {
    if (!project) return;
    setBusy(true); setError('');
    try { setKey(await createAppKey(token, project, `deployment ${name}`)); } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  const code = deploymentSnippet(snippet, baseUrl, { name, model_name: modelName }, key?.secret, request);
  return <>
    <dl className="deploy-model-facts">
      <div><dt>{t('use.address')}</dt><dd><CommandLine className="deploy-model-value" command={baseUrl} label={t('use.address')} />
        <small>{onlyThisComputer(origin) ? t('use.address.here') : t('use.address.server', { host: new URL(origin).host })}</small></dd></div>
      <div><dt>{t('use.model')}</dt><dd><CommandLine className="deploy-model-value" command={name} label={t('use.model')} /></dd></div>
      <div><dt>{t('use.key')}</dt><dd>{key
        ? <><CommandLine className="deploy-model-value" command={key.secret} label={t('use.key')} /><small>{t('use.key.once')}</small></>
        : <><Button type="button" size="sm" disabled={busy || !project} onClick={() => void createKey()}><KeyRound size={15} aria-hidden="true" />{t('use.key.create')}</Button><small>{t('use.key.why')}</small></>}</dd></div>
    </dl>
    <div className="deploy-model-snippet">
      <div className="deploy-model-snippet-head">
        <SegmentedControl<Snippet> label={t('use.example')} value={snippet} onChange={setSnippet} options={[{ value: 'python', label: 'Python' }, { value: 'curl', label: 'curl' }]} />
        <CopyResponseButton text={code} label={t('use.copy')} copied={t('use.copied')} />
      </div>
      <pre dir="ltr" tabIndex={0} aria-label={t('use.example')}><code>{code}</code></pre>
      {error && <Notice tone="error" role="alert">{error}</Notice>}
    </div>
  </>;
}
