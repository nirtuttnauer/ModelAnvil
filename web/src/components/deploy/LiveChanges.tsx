import { useState } from 'react';
import { History, Undo2 } from 'lucide-react';
import { errorMessage } from '../../api/client';
import { rollbackDeployment, type Deployment, type DeploymentHistory } from '../../api/deployments';
import { t } from '../../i18n';
import { Button, Notice, When } from '../ui';
import './deploy-model.css';

/** What went live lately under one name, and the way back to the version before it, after one confirmation. */
export function LiveChanges({ token, deployment, previous, label, onChange }: {
  token: string; deployment: Deployment; /** What a rollback brings back, in words. */ previous: string; label(entry: DeploymentHistory): string; onChange(next: Deployment): void;
}) {
  const [asking, setAsking] = useState(false), [busy, setBusy] = useState(false), [error, setError] = useState('');
  async function goBack() {
    setBusy(true); setError('');
    try { onChange(await rollbackDeployment(token, deployment.name)); setAsking(false); } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  const possible = deployment.can_roll_back;
  return <div className="deploy-model-history">
    <h4><History size={15} aria-hidden="true" />{t('use.changes')}</h4>
    <ol>{deployment.history.slice(0, 3).map(entry => <li key={entry.at + entry.action}><span dir="auto">{label(entry)}</span><When value={entry.at} /></li>)}</ol>
    {asking && <Notice tone="caution" as="p">{t('use.back.confirm', { version: previous, name: deployment.name })}</Notice>}
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    <div data-ui="actions">
      <Button type="button" size="sm" disabled={busy || !possible} aria-describedby={possible ? undefined : `no-way-back-${deployment.name}`} onClick={() => asking ? void goBack() : setAsking(true)}>
        <Undo2 size={15} aria-hidden="true" />{asking ? t('use.back.yes') : possible ? t('use.back', { version: previous }) : t('use.back.plain')}</Button>
      {asking && <Button type="button" size="sm" variant="quiet" disabled={busy} onClick={() => setAsking(false)}>{t('common.cancel')}</Button>}
      {!possible && <small className="muted" id={`no-way-back-${deployment.name}`}>{t('use.back.none')}</small>}
    </div>
  </div>;
}
