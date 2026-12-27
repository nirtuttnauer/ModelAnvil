import { Identifier } from '../shared/Identifier';
import { useEffect, useState } from 'react';
import { apiRequest, errorMessage } from '../../api/client';
import { t } from '../../i18n';

type UpdateStatus = { current: string; latest: string | null; update_available: boolean; checked: boolean; release_url?: string; releases_url: string; desktop?: { key?: { id: string; fingerprint: string } | null } };

export function BuildIdentity({ token, refreshKey }: { token: string; refreshKey: number }) {
  const [server, setServer] = useState<typeof __API_BUILD__ | null>(null);
  const [update, setUpdate] = useState<UpdateStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    const controller = new AbortController(); setServer(null); setUpdate(null); setError(null);
    if (token.trim()) {
      apiRequest<typeof __API_BUILD__>('/api/v1/build/', token, { signal: controller.signal })
        .then(value => { if (!controller.signal.aborted) setServer(value); })
        .catch(e => { if (!controller.signal.aborted) setError(errorMessage(e)); });
      // Best effort: an older server or an offline install just shows no update line.
      apiRequest<UpdateStatus>('/api/v1/updates/', token, { signal: controller.signal })
        .then(value => { if (!controller.signal.aborted) setUpdate(value); })
        .catch(() => undefined);
    }
    return () => controller.abort();
  }, [token, refreshKey]);
  const compatible = server?.protocol === __API_BUILD__.protocol;
  const matching = compatible && server?.source_digest === __API_BUILD__.source_digest;
  const version = server?.version || __API_BUILD__.version;
  return <div className="build-info">
    <span className="build-info-version"><strong>{version ? t('settings.version', { version }) : 'ModelAnvil'}</strong></span>
    {update?.update_available && update.latest && <small className="build-info-update" role="status">
      {t('settings.updateAvailable', { version: update.latest })}{' '}
      <a href={update.release_url || update.releases_url} target="_blank" rel="noreferrer">{t('settings.updateSeeRelease')}</a>
    </small>}
    {update?.checked && !update.update_available && <small>{t('settings.upToDate')}</small>}
    {update?.desktop?.key && <small className="build-info-key">
      {t('settings.updateKey', { id: update.desktop.key.id })} <code dir="ltr">{update.desktop.key.fingerprint}</code>
    </small>}
    <span>ModelAnvil <Identifier value={__API_BUILD__.revision} label="Client source revision" /><Identifier value={__API_BUILD__.source_digest} label="Client source digest" /></span>
    {server && <small role={matching ? undefined : 'alert'}>{matching ? 'API build matches' : compatible ? 'API build changed; rebuild or reload this client before acceptance testing' : 'API protocol incompatible; install matching browser and API builds'} · Imports: {server.dataset_formats.join(', ').toUpperCase()}</small>}
    {error && <small>API build check unavailable: {error}</small>}
  </div>;
}
